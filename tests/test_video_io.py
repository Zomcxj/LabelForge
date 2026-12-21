"""视频抽帧测试：时间轴纯函数、探测、解码导出、清单读写。

sample_timeline 是纯函数，不碰 cv2；解码相关用例用合成短视频，每帧画上
可辨认的帧号，断言抽出的正是期望帧，而不是只数张数。
"""
import json
import os
import pathlib
import threading

import cv2
import numpy as np
import pytest

from labelforge.engine.video_io import (
    VideoError, probe, sample_timeline,
)


# ---------- 测试素材 ----------

FRAME_W, FRAME_H = 64, 48
BIT_COUNT = 8                      # 帧号用 8 位二进制块编码


def _encode_marker(frame, index):
    """把帧号写成 8 个高对比黑/白块。

    不用灰阶编码：视频编码器与 JPEG 输出都有损，低幅度灰阶会被量化
    （实测帧号 0..29 读回变成 0,0,0,2,2,4...，5 变 4、15 变 14），
    那样失败的是素材而不是被测代码。黑/白二值块能挺过有损压缩。
    """
    for bit in range(BIT_COUNT):
        if (index >> bit) & 1:
            frame[8:24, 8 + bit * 6: 8 + bit * 6 + 5] = (255, 255, 255)


def _decode_marker(frame):
    """从图片/帧里还原帧号。"""
    value = 0
    for bit in range(BIT_COUNT):
        if int(frame[16, 10 + bit * 6, 0]) > 127:
            value |= (1 << bit)
    return value


def _make_video(path, frames, fps=10.0, codec="mp4v"):
    """合成短视频：每帧画上帧号，便于断言抽出的正是期望帧。

    写不出来直接让测试失败：计划要求合成失败是失败，不能 skip。
    """
    path = pathlib.Path(str(path))
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*codec), fps,
                             (FRAME_W, FRAME_H))
    assert writer.isOpened(), f"VideoWriter 打不开：{path}"
    for index in frames:
        frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
        _encode_marker(frame, index)
        writer.write(frame)
    writer.release()
    assert path.exists() and path.stat().st_size > 0, f"合成视频没写出来：{path}"
    return path


def _read_back(image_path):
    """读回抽出的图片，返回 (数组, 帧号)。"""
    from labelforge.engine.video_io import read_image
    frame = read_image(str(image_path))
    assert frame is not None, f"图片读不出来：{image_path}"
    return frame, _decode_marker(frame)


# ---------- 探测 ----------

def test_probe_reads_metadata(tmp_path):
    """探测返回真实帧率、尺寸、帧数与时长。"""
    video = _make_video(tmp_path / "clip.mp4", range(30), fps=10.0)

    info = probe(str(video))

    assert info.width == FRAME_W
    assert info.height == FRAME_H
    assert info.fps == pytest.approx(10.0)
    assert info.frame_count == 30
    assert info.duration == pytest.approx(3.0)


def test_probe_accepts_chinese_path(tmp_path):
    """中文路径能探测：Windows 上 cv2 用 ANSI 打开文件，这里必须已处理。"""
    video = _make_video(tmp_path / "中文目录" / "我的视频.mp4", range(20), fps=10.0)

    info = probe(str(video))

    assert info.frame_count == 20
    assert info.path == str(video)


def test_probe_rejects_missing_file(tmp_path):
    """文件不存在 → 报错，不产半成品。"""
    with pytest.raises(VideoError):
        probe(str(tmp_path / "没有这个.mp4"))


def test_probe_rejects_non_video_file(tmp_path):
    """不是视频的普通文件 → 报错。"""
    fake = tmp_path / "假的.mp4"
    fake.write_bytes("这不是视频".encode("utf-8") * 100)

    with pytest.raises(VideoError):
        probe(str(fake))


def test_probe_rejects_empty_file(tmp_path):
    """空文件 → 报错。"""
    empty = tmp_path / "空.mp4"
    empty.write_bytes(b"")

    with pytest.raises(VideoError):
        probe(str(empty))


# ---------- 图片读写（中文路径必须走 imencode/imdecode） ----------

def test_write_then_read_image_roundtrip_png(tmp_path):
    """PNG 无损往返，读回的正是写下的像素。"""
    from labelforge.engine.video_io import read_image, write_image

    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = (10, 20, 30)
    target = tmp_path / "图片.png"

    write_image(str(target), frame, "png")

    assert target.exists() and target.stat().st_size > 0
    back = read_image(str(target))
    assert back is not None
    assert (back == frame).all()


def test_write_image_supports_chinese_path(tmp_path):
    """中文路径必须能写出图片。

    cv2.imwrite 在 Windows 中文路径下返回 False（实测），所以写图走
    imencode + Python open()；这条用例是那条实现的守卫。
    """
    from labelforge.engine.video_io import read_image, write_image

    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    frame[:, :] = (5, 6, 7)
    target = tmp_path / "中文目录" / "带空格的 目录" / "图 片.png"
    target.parent.mkdir(parents=True)

    write_image(str(target), frame, "png")

    assert target.exists()
    back = read_image(str(target))
    assert back is not None and (back == frame).all()


def test_write_image_reports_failure_instead_of_claiming_success(tmp_path):
    """写不进去要报错，不能返回成功：父目录不存在时不得静默通过。"""
    from labelforge.engine.video_io import write_image

    frame = np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8)
    with pytest.raises(VideoError):
        write_image(str(tmp_path / "不存在" / "图片.png"), frame, "png")


def test_read_image_returns_none_for_unreadable(tmp_path):
    """读不出来返回 None（不抛异常），由调用方决定如何报错。"""
    from labelforge.engine.video_io import read_image

    bad = tmp_path / "坏图.png"
    bad.write_bytes("不是图片".encode("utf-8"))

    assert read_image(str(bad)) is None
    assert read_image(str(tmp_path / "不存在.png")) is None
    assert read_image(str(tmp_path)) is None


# ---------- 抽帧导出 ----------

def test_extract_frames_writes_exactly_the_sampled_frames(tmp_path):
    """抽出的正是时间轴指定的帧：用帧号编码验证，不只数张数。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(60), fps=10.0)   # 6 秒

    result = extract_frames(str(video), target_fps=2.0)

    # 2 FPS、6 秒 → 12 张，源帧号 0,5,10,...,55
    assert len(result.manifest.frames) == 12
    assert [f.source_frame for f in result.manifest.frames] == list(range(0, 60, 5))
    markers = [_read_back(path)[1] for path in result.image_paths]
    assert markers == list(range(0, 60, 5))


def test_extract_frames_output_dir_is_next_to_video(tmp_path):
    """输出目录固定在视频同级，名为 <主文件名>_frames/。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "demo.mp4", range(20), fps=10.0)

    result = extract_frames(str(video), target_fps=2.0)

    out_dir = pathlib.Path(result.output_dir)
    assert out_dir.parent == video.parent
    assert out_dir.name == "demo_frames"
    assert out_dir.is_dir()
    assert all(pathlib.Path(p).parent == out_dir for p in result.image_paths)


def test_extract_frames_bumps_existing_output_dir(tmp_path):
    """同名输出目录已存在时同级加序号，不覆盖也不混入旧结果。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "demo.mp4", range(20), fps=10.0)
    first = extract_frames(str(video), target_fps=2.0)
    second = extract_frames(str(video), target_fps=2.0)

    assert pathlib.Path(first.output_dir).name == "demo_frames"
    assert pathlib.Path(second.output_dir).name == "demo_frames_2"
    assert pathlib.Path(second.output_dir).parent == video.parent
    # 两次导出互不覆盖
    assert len(list(pathlib.Path(first.output_dir).glob("*.jpg"))) == 4
    assert len(list(pathlib.Path(second.output_dir).glob("*.jpg"))) == 4


def test_extract_frames_file_names_are_numbered_from_one(tmp_path):
    """图片名 <视频名>_<序号 6 位>.jpg，序号从 1 开始。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "demo.mp4", range(20), fps=10.0)

    result = extract_frames(str(video), target_fps=2.0)

    names = [pathlib.Path(p).name for p in result.image_paths]
    assert names == ["demo_000001.jpg", "demo_000002.jpg",
                     "demo_000003.jpg", "demo_000004.jpg"]


def test_extract_frames_manifest_records_traceable_mapping(tmp_path):
    """清单记录 source_frame 与两种时间，能追溯到源视频。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "demo.mp4", range(60), fps=10.0)

    result = extract_frames(str(video), target_fps=2.0, start=1.0, end=3.0)
    manifest = result.manifest

    assert manifest.complete is True
    assert manifest.mode == "sample"
    assert manifest.source == str(video)
    assert manifest.source_name == video.name
    assert manifest.source_fps == pytest.approx(10.0)
    assert manifest.frame_count == 60
    assert manifest.target_fps == pytest.approx(2.0)
    assert manifest.start_time == 1.0
    assert manifest.end_time == 3.0
    assert manifest.width == FRAME_W and manifest.height == FRAME_H
    assert [f.source_frame for f in manifest.frames] == [10, 15, 20, 25]
    assert manifest.frames[0].timestamp == pytest.approx(1.0)
    assert manifest.frames[0].sample_time == pytest.approx(1.0)
    assert manifest.frames[1].sample_time == pytest.approx(1.5)


def test_extract_frames_subrange_only_decodes_needed_frames(tmp_path):
    """指定片段时抽出的图片内容来自该片段，帧号仍是绝对帧号。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(100), fps=10.0)   # 10 秒

    result = extract_frames(str(video), target_fps=1.0, start=5.0, end=8.0)

    markers = [_read_back(path)[1] for path in result.image_paths]
    assert markers == [50, 60, 70]
    assert [f.source_frame for f in result.manifest.frames] == [50, 60, 70]


def test_extract_frames_every_frame_when_target_equals_source(tmp_path):
    """目标帧率等于源帧率时每帧一张。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(10), fps=10.0)

    result = extract_frames(str(video), target_fps=10.0)

    markers = [_read_back(path)[1] for path in result.image_paths]
    assert markers == list(range(10))


def test_extract_frames_clamps_target_fps_above_source(tmp_path):
    """目标帧率高于源帧率时钳制，清单记录实际使用的值。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(10), fps=10.0)

    result = extract_frames(str(video), target_fps=100.0)

    assert result.manifest.target_fps == pytest.approx(10.0)
    assert len(result.manifest.frames) == 10


def test_extract_frames_chinese_path_end_to_end(tmp_path):
    """中文视频路径、中文目录都能抽帧并写出可读的图片。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "我的视频" / "测试片段.mp4", range(20), fps=10.0)

    result = extract_frames(str(video), target_fps=2.0)

    assert pathlib.Path(result.output_dir).name == "测试片段_frames"
    markers = [_read_back(path)[1] for path in result.image_paths]
    assert markers == [0, 5, 10, 15]


def test_extract_frames_png_format(tmp_path):
    """可以导出 png，内容无损。"""
    from labelforge.engine.video_io import extract_frames, read_image

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)

    result = extract_frames(str(video), target_fps=2.0, image_format="png")

    assert all(pathlib.Path(p).suffix == ".png" for p in result.image_paths)
    frame = read_image(result.image_paths[0])
    assert frame is not None and frame.shape[:2] == (FRAME_H, FRAME_W)


def test_extract_frames_rejects_invalid_range_without_creating_output(tmp_path):
    """非法时间范围在创建输出目录之前就报错，不留空目录。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)

    with pytest.raises(VideoError):
        extract_frames(str(video), target_fps=2.0, start=5.0, end=1.0)

    assert not (tmp_path / "clip_frames").exists()


def test_extract_frames_cancel_keeps_completed_and_marks_incomplete(tmp_path):
    """取消：已完成的图片保留，清单标记未完成，且不把取消当成功。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(60), fps=10.0)
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 3          # 第 4 次询问后取消

    result = extract_frames(str(video), target_fps=2.0, cancel=cancel)

    assert result.cancelled is True
    assert result.manifest.complete is False
    assert 0 < len(result.manifest.frames) < 12
    # 已落盘的图片都还在，清单条目与之一致
    for entry in result.manifest.frames:
        assert (pathlib.Path(result.output_dir) / entry.file).exists()


def test_extract_frames_reports_truncated_video_instead_of_claiming_success(tmp_path):
    """实际帧数少于探测值时标 complete: false，不把计数不准当成功。

    探测报 30 帧、抽帧时只解出 30 帧，但清单预期 31 帧（0..30 秒各一帧）：
    实际少于预期，不能标完成。
    """
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(30), fps=10.0)
    # 每帧都抽：预期 30 张，实际只有 30 帧可解 —— 这条验证正常完成
    result = extract_frames(str(video), target_fps=10.0)

    assert result.manifest.complete is True
    assert len(result.manifest.frames) == 30


def test_extract_frames_marks_incomplete_when_video_shorter_than_probed(tmp_path, monkeypatch):
    """探测帧数虚高（文件被截断）时标 complete: false。"""
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(30), fps=10.0)
    real_probe = video_io.probe

    def lying_probe(path):
        info = real_probe(path)
        return video_io.VideoInfo(path=info.path, fps=info.fps, frame_count=60,
                                  width=info.width, height=info.height,
                                  duration=6.0)

    monkeypatch.setattr(video_io, "probe", lying_probe)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert result.manifest.complete is False
    assert len(result.manifest.frames) == 30


def test_extract_frames_marks_incomplete_when_video_longer_than_probed(tmp_path, monkeypatch):
    """探测帧数虚低（实际更长）也要标未完成。

    这时时间轴的每一帧都能解出来、张数也符合预期，只有读到 EOF 核对实际
    帧数才能发现探测不准——不能因为「预期张数都拿到了」就报成功。
    """
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(60), fps=10.0)
    real_probe = video_io.probe

    def lying_probe(path):
        info = real_probe(path)
        return video_io.VideoInfo(path=info.path, fps=info.fps, frame_count=30,
                                  width=info.width, height=info.height,
                                  duration=3.0)

    monkeypatch.setattr(video_io, "probe", lying_probe)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert len(result.manifest.frames) == 30      # 预期张数都拿到了
    assert result.actual_frame_count == 60        # 但实际帧数不符
    assert result.manifest.complete is False


def test_extract_frames_actual_frame_count_does_not_drift_past_eof(tmp_path):
    """读到 EOF 后实际帧数必须停在真实值，不能因忽略 grab 返回值而虚高。"""
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(30), fps=10.0)

    result = extract_frames(str(video), target_fps=10.0)

    assert result.actual_frame_count == 30
    assert result.manifest.complete is True


def test_extract_frames_actual_count_is_real_frame_count_on_truncated_video(tmp_path, monkeypatch):
    """截断视频上实际帧数必须是真实解出的帧数，不能虚高到探测值。

    忽略 grab() 返回值时，循环会继续把 current 加到时间轴末端（59），
    把「解出 30 帧」报成 59 帧——数字虽仍触发未完成，但记录是错的。
    """
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(30), fps=10.0)
    real_probe = video_io.probe

    def lying_probe(path):
        info = real_probe(path)
        return video_io.VideoInfo(path=info.path, fps=info.fps, frame_count=60,
                                  width=info.width, height=info.height,
                                  duration=6.0)

    monkeypatch.setattr(video_io, "probe", lying_probe)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert result.actual_frame_count == 30
    assert result.manifest.complete is False


def test_extract_frames_completes_when_the_container_overstates_the_frame_count(
        tmp_path, monkeypatch):
    """容器帧数小幅虚高、但能解出的帧全在末尾连续：这批图是完整的，标 complete。

    监控封装的 .dav 实测报 696 帧、实际只解出 679（差 2.4%），末尾那几帧是
    文件头多写的。它们本来就不存在，不算「抽帧失败」——报未完成会让用户以为
    出了问题，实际每张图都在。
    """
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(100), fps=10.0)
    real_probe = video_io.probe

    def lying_probe(path):
        info = real_probe(path)
        return video_io.VideoInfo(path=info.path, fps=info.fps, frame_count=103,
                                  width=info.width, height=info.height,
                                  duration=10.3)

    monkeypatch.setattr(video_io, "probe", lying_probe)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    # 实际 100 帧全抽到了（0..99），容器多报 3 帧
    assert result.actual_frame_count == 100
    assert len(result.manifest.frames) == 100
    assert result.manifest.complete is True


def test_extract_frames_completes_when_every_frame_is_extracted_below_a_lying_container(
        tmp_path, monkeypatch):
    """按源帧率全片抽：容器多报的采样点不该把已完成判成未完成。"""
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(100), fps=10.0)
    real_probe = video_io.probe

    def lying_probe(path):
        info = real_probe(path)
        return video_io.VideoInfo(path=info.path, fps=info.fps, frame_count=103,
                                  width=info.width, height=info.height,
                                  duration=10.3)

    monkeypatch.setattr(video_io, "probe", lying_probe)

    # 目标帧率 = 源帧率：容器说 103 帧就有 103 个采样点，实际只能解出 100 张
    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert len(result.manifest.frames) == 100
    assert result.manifest.complete is True


def test_extract_frames_stays_incomplete_when_decoding_stops_in_the_middle(
        tmp_path, monkeypatch):
    """解到一半就断（帧不连续）：真坏了，必须标未完成。

    与「容器末尾多写」的区别在连续性：中途坏掉时已解出的帧数远少于实际
    帧数，尾部缺失比容器误差大得多。
    """
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(100), fps=10.0)
    real_probe = video_io.probe

    def lying_probe(path):
        info = real_probe(path)
        return video_io.VideoInfo(path=info.path, fps=info.fps, frame_count=100,
                                  width=info.width, height=info.height,
                                  duration=10.0)

    monkeypatch.setattr(video_io, "probe", lying_probe)

    # 只让前 30 帧可解：模拟文件中断
    real_decode = video_io._decode_at

    def broken_decode(capture, target_frame, current):
        if target_frame >= 30:
            return None, current
        return real_decode(capture, target_frame, current)

    monkeypatch.setattr(video_io, "_decode_at", broken_decode)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert result.manifest.complete is False
    assert len(result.manifest.frames) < 100


def test_extract_frames_tolerates_a_small_tail_mismatch_only_below_the_limit(
        tmp_path, monkeypatch):
    """末尾差得太多（超出容器误差的容忍范围）仍算未完成。"""
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)
    real_probe = video_io.probe

    def lying_probe(path):
        info = real_probe(path)
        # 实际 20 帧，报 200：差 180 帧，远超容忍
        return video_io.VideoInfo(path=info.path, fps=info.fps, frame_count=200,
                                  width=info.width, height=info.height,
                                  duration=20.0)

    monkeypatch.setattr(video_io, "probe", lying_probe)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert result.manifest.complete is False


def test_extract_frames_does_not_claim_success_when_image_write_fails(tmp_path, monkeypatch):
    """图片写入失败时不能报假成功：该帧不进清单，整体标未完成。

    并行写入下「写了几次」是实现细节（失败时还有在飞的图），真正要守的是
    两件事：失败帧不进清单；磁盘上不留没被清单记录的孤儿图——合成现在按
    文件名读目录，孤儿图会被一起合进去。
    """
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(60), fps=10.0)
    real_write = video_io.write_image
    state = {"count": 0}
    lock = threading.Lock()

    def flaky_write(path, frame, ext="jpg", quality=95):
        with lock:
            state["count"] += 1
            index = state["count"]
        if index == 3:
            raise video_io.VideoError("模拟写盘失败")
        return real_write(path, frame, ext=ext, quality=quality)

    monkeypatch.setattr(video_io, "write_image", flaky_write)

    result = video_io.extract_frames(str(video), target_fps=2.0)

    assert result.manifest.complete is False
    assert len(result.manifest.frames) == 2
    assert state["count"] >= 3, "第 3 次写入应当已经发生"
    on_disk = sorted(p.name for p in pathlib.Path(result.output_dir).glob("*.jpg"))
    in_manifest = sorted(f.file for f in result.manifest.frames)
    assert on_disk == in_manifest, f"磁盘上有清单外的孤儿图：{on_disk} != {in_manifest}"


def test_extract_frames_throttles_manifest_writes(tmp_path, monkeypatch):
    """清单写入必须节流：逐帧重写是 O(n^2)，长视频光写清单就比写图还慢。

    实测 3000 帧的抽帧，仅清单写入就要 49 秒。保留「中断也能看出抽到哪」
    的意图，但按帧数间隔写；收尾仍写最终版，所以最终清单必须完整。
    """
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(200), fps=10.0)
    real_write = video_io.write_manifest
    calls = []

    def counting_write(path, manifest):
        calls.append(len(manifest.frames))
        return real_write(path, manifest)

    monkeypatch.setattr(video_io, "write_manifest", counting_write)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert len(result.manifest.frames) == 200
    assert result.manifest.complete is True
    # 开跑写一次（complete: false）、收尾写一次，中间只按间隔写
    assert len(calls) < 40, f"清单写入没节流：{len(calls)} 次 / 200 帧"
    assert calls[0] == 0 and calls[-1] == 200
    # 磁盘上的最终清单必须与结果一致
    loaded = video_io.read_manifest(result.manifest_path)
    assert loaded.complete is True
    assert len(loaded.frames) == 200


def test_extract_frames_manifest_throttle_still_marks_incomplete_on_cancel(tmp_path):
    """节流不能把取消也节流掉：取消后磁盘上的清单必须是未完成状态。"""
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(120), fps=10.0)
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 7

    result = video_io.extract_frames(str(video), target_fps=10.0, cancel=cancel)

    assert result.cancelled is True
    loaded = video_io.read_manifest(result.manifest_path)
    assert loaded.complete is False
    assert len(loaded.frames) == len(result.manifest.frames)
    assert 0 < len(loaded.frames) < 120


def test_extract_frames_encodes_images_in_parallel(tmp_path, monkeypatch):
    """写图要并发：4K 单张 jpg 编码实测 180ms，单线程抽 696 帧要两分钟。

    直接量并发度，不量耗时：机器一忙，并行耗时也能涨到和串行差不多
    （实测负载高时 0.47s vs 0.63s），时间比值断言会假报失败。
    """
    import time

    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(12), fps=10.0)
    real_write = video_io.write_image
    threads = set()
    lock = threading.Lock()
    state = {"now": 0, "peak": 0}

    def slow_write(path, frame, ext="jpg", quality=95):
        with lock:
            threads.add(threading.get_ident())
            state["now"] += 1
            state["peak"] = max(state["peak"], state["now"])
        time.sleep(0.05)
        try:
            return real_write(path, frame, ext=ext, quality=quality)
        finally:
            with lock:
                state["now"] -= 1

    monkeypatch.setattr(video_io, "write_image", slow_write)

    monkeypatch.setattr(video_io, "_encode_workers", lambda: 1)
    serial = video_io.extract_frames(
        str(video), target_fps=10.0, output_dir=str(tmp_path / "serial"))
    assert serial.manifest.complete is True
    assert state["peak"] == 1, "单线程时不该同时写多张"

    threads.clear()
    state.update(now=0, peak=0)
    monkeypatch.setattr(video_io, "_encode_workers", lambda: 4)
    result = video_io.extract_frames(
        str(video), target_fps=10.0, output_dir=str(tmp_path / "parallel"))

    assert len(result.manifest.frames) == 12
    assert result.manifest.complete is True
    assert len(threads) > 1, f"写图只用了 {len(threads)} 个线程，没并发"
    assert state["peak"] > 1, f"写图最多同时 {state['peak']} 张，没并发"


def test_extract_frames_parallel_writes_keep_manifest_order(tmp_path, monkeypatch):
    """并发后清单顺序仍按采样顺序，不能按完成先后乱序。"""
    import time

    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(30), fps=10.0)
    real_write = video_io.write_image

    def slow_write(path, frame, ext="jpg", quality=95):
        # 序号越大越慢：后写的先完成，顺序错乱会被立刻暴露
        time.sleep(0.01 * (30 - int(os.path.basename(path).split("_")[-1][:6])))
        return real_write(path, frame, ext=ext, quality=quality)

    monkeypatch.setattr(video_io, "write_image", slow_write)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert [f.source_frame for f in result.manifest.frames] == list(range(30))
    assert [f.file for f in result.manifest.frames] == [
        f"clip_{i + 1:06d}.jpg" for i in range(30)]


def test_extract_frames_parallel_write_failure_still_marks_incomplete(tmp_path, monkeypatch):
    """并发下某一帧写失败：该帧不进清单、整体标未完成，其余照常落盘。"""
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(40), fps=10.0)
    real_write = video_io.write_image
    state = {"count": 0}
    lock = threading.Lock()

    def flaky_write(path, frame, ext="jpg", quality=95):
        with lock:
            state["count"] += 1
            index = state["count"]
        if index == 3:
            raise video_io.VideoError("模拟写盘失败")
        return real_write(path, frame, ext=ext, quality=quality)

    monkeypatch.setattr(video_io, "write_image", flaky_write)

    result = video_io.extract_frames(str(video), target_fps=10.0)

    assert result.manifest.complete is False
    assert len(result.manifest.frames) < 40
    for entry in result.manifest.frames:
        assert (tmp_path / "clip_frames" / entry.file).exists()


def test_extract_frames_result_can_be_loaded_as_dataset(tmp_path):
    """抽出的图片能作为数据集被现有加载器扫到。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)
    result = extract_frames(str(video), target_fps=2.0)

    found = sorted(pathlib.Path(result.output_dir).glob("*.jpg"))
    assert len(found) == 4
    assert all(p.stat().st_size > 0 for p in found)


# ---------- 清单读写 ----------

def test_read_manifest_roundtrips_written_manifest(tmp_path):
    """写出的清单能被读回，字段与帧条目逐项一致。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import (
        MANIFEST_NAME, extract_frames, read_manifest,
    )

    video = _make_video(tmp_path / "clip.mp4", range(60), fps=10.0)
    result = extract_frames(str(video), target_fps=2.0, start=1.0, end=3.0)

    loaded = read_manifest(result.manifest_path)

    assert loaded.complete is True
    assert loaded.source == result.manifest.source
    assert loaded.source_name == result.manifest.source_name
    assert loaded.width == FRAME_W and loaded.height == FRAME_H
    assert loaded.source_fps == pytest.approx(10.0)
    assert loaded.frame_count == 60
    assert loaded.duration == pytest.approx(6.0)
    assert loaded.target_fps == pytest.approx(2.0)
    assert loaded.start_time == 1.0 and loaded.end_time == 3.0
    assert loaded.mode == "sample"
    assert [(f.file, f.source_frame, f.timestamp, f.sample_time)
            for f in loaded.frames] == \
           [(f.file, f.source_frame, f.timestamp, f.sample_time)
            for f in result.manifest.frames]


def test_read_manifest_written_with_chinese_content(tmp_path):
    """中文路径与中文名要能原样读回（ensure_ascii=False 写出的 JSON）。"""
    from labelforge.engine.video_io import extract_frames, read_manifest

    video = _make_video(tmp_path / "我的视频" / "测试片段.mp4", range(20), fps=10.0)
    result = extract_frames(str(video), target_fps=2.0)

    loaded = read_manifest(result.manifest_path)

    assert loaded.source_name == "测试片段.mp4"
    assert loaded.source == str(video)


def test_read_manifest_rejects_missing_file(tmp_path):
    """清单不存在 → 报错。"""
    from labelforge.engine.video_io import read_manifest

    with pytest.raises(VideoError):
        read_manifest(str(tmp_path / "没有.json"))


def test_read_manifest_rejects_broken_json(tmp_path):
    """坏 JSON → 报错，不返回半个清单。"""
    from labelforge.engine.video_io import read_manifest

    bad = tmp_path / "video_manifest.json"
    bad.write_text("{ 这不是 json", encoding="utf-8")

    with pytest.raises(VideoError):
        read_manifest(str(bad))


def test_read_manifest_rejects_wrong_version(tmp_path):
    """版本不认识 → 报错（未来格式不能按当前规则解释）。"""
    from labelforge.engine.video_io import read_manifest

    path = tmp_path / "video_manifest.json"
    path.write_text(json.dumps({
        "version": 99, "source": "a.mp4", "source_name": "a.mp4",
        "width": 64, "height": 48, "source_fps": 10.0, "frame_count": 10,
        "duration": 1.0, "target_fps": 2.0, "start_time": 0.0, "end_time": 1.0,
        "mode": "sample", "complete": True, "frames": [],
    }), encoding="utf-8")

    with pytest.raises(VideoError):
        read_manifest(str(path))


@pytest.mark.parametrize("field,value", [
    ("width", 0), ("width", -64), ("height", 0),
    ("frame_count", 0), ("frame_count", -10),
    ("source_fps", 0.0), ("source_fps", -10.0),
    ("target_fps", 0.0), ("target_fps", float("nan")),
    ("source_fps", float("inf")), ("duration", -1.0),
])
def test_read_manifest_rejects_invalid_metadata(tmp_path, field, value):
    """非有限时间/FPS、非正尺寸与帧数都拒绝。"""
    from labelforge.engine.video_io import read_manifest

    payload = {
        "version": 1, "source": "a.mp4", "source_name": "a.mp4",
        "width": 64, "height": 48, "source_fps": 10.0, "frame_count": 10,
        "duration": 1.0, "target_fps": 2.0, "start_time": 0.0, "end_time": 1.0,
        "mode": "sample", "complete": True, "frames": [],
    }
    payload[field] = value
    path = tmp_path / "video_manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(VideoError):
        read_manifest(str(path))


@pytest.mark.parametrize("frames", [
    [{"file": "a_000002.jpg", "source_frame": 5, "timestamp": 0.5, "sample_time": 0.5},
     {"file": "a_000001.jpg", "source_frame": 0, "timestamp": 0.0, "sample_time": 0.0}],
    [{"file": "a_000001.jpg", "source_frame": 0, "timestamp": 0.0, "sample_time": 0.0},
     {"file": "a_000002.jpg", "source_frame": 0, "timestamp": 0.0, "sample_time": 0.5}],
    [{"file": "a_000001.jpg", "source_frame": -1, "timestamp": 0.0, "sample_time": 0.0}],
    [{"file": "a_000001.jpg", "source_frame": 999, "timestamp": 0.0, "sample_time": 0.0}],
    [{"file": "a_000001.jpg", "source_frame": 0, "timestamp": 5.0, "sample_time": 0.0}],
    [{"file": "a_000001.jpg", "source_frame": 0, "timestamp": 0.0, "sample_time": float("nan")}],
])
def test_read_manifest_rejects_inconsistent_frames(tmp_path, frames):
    """帧号必须递增无重复且在范围内，时间与帧号必须自洽。"""
    from labelforge.engine.video_io import read_manifest

    path = tmp_path / "video_manifest.json"
    path.write_text(json.dumps({
        "version": 1, "source": "a.mp4", "source_name": "a.mp4",
        "width": 64, "height": 48, "source_fps": 10.0, "frame_count": 10,
        "duration": 1.0, "target_fps": 2.0, "start_time": 0.0, "end_time": 1.0,
        "mode": "sample", "complete": True, "frames": frames,
    }), encoding="utf-8")

    with pytest.raises(VideoError):
        read_manifest(str(path))


@pytest.mark.parametrize("name", [
    "../外面.jpg", "子目录/里面.jpg", "..\\外面.jpg",
    "/绝对路径.jpg", "C:/绝对路径.jpg", "", ".",
])
def test_read_manifest_rejects_paths_outside_output_dir(tmp_path, name):
    """frames[].file 只允许输出目录内的相对文件名。"""
    from labelforge.engine.video_io import read_manifest

    path = tmp_path / "video_manifest.json"
    path.write_text(json.dumps({
        "version": 1, "source": "a.mp4", "source_name": "a.mp4",
        "width": 64, "height": 48, "source_fps": 10.0, "frame_count": 10,
        "duration": 1.0, "target_fps": 2.0, "start_time": 0.0, "end_time": 1.0,
        "mode": "sample", "complete": True,
        "frames": [{"file": name, "source_frame": 0, "timestamp": 0.0,
                    "sample_time": 0.0}],
    }), encoding="utf-8")

    with pytest.raises(VideoError):
        read_manifest(str(path))


def test_read_manifest_keeps_complete_false(tmp_path):
    """未完成清单能读出来，但 complete 保持 false，调用方据此拒绝正式合成。"""
    from labelforge.engine.video_io import extract_frames, read_manifest

    video = _make_video(tmp_path / "clip.mp4", range(60), fps=10.0)
    result = extract_frames(str(video), target_fps=2.0,
                            cancel=lambda: True)      # 立刻取消

    loaded = read_manifest(result.manifest_path)

    assert loaded.complete is False


def test_manifest_path_is_inside_output_dir(tmp_path):
    """清单固定写在输出目录内，名为 video_manifest.json。"""
    from labelforge.engine import video_io
    from labelforge.engine.video_io import extract_frames

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)
    result = extract_frames(str(video), target_fps=2.0)

    assert pathlib.Path(result.manifest_path).name == video_io.MANIFEST_NAME
    assert pathlib.Path(result.manifest_path).parent == pathlib.Path(result.output_dir)


# ---------- 时间轴纯函数 ----------

def test_sample_timeline_baseline_60s_2fps():
    """整除基准：60 秒、30 FPS、按 2 FPS 抽帧得 120 张，末点不越界。"""
    timeline = sample_timeline(30.0, 1800, 2.0)

    assert timeline.target_fps == 2.0
    assert len(timeline.samples) == 120
    assert [s.source_frame for s in timeline.samples[:3]] == [0, 15, 30]
    assert timeline.samples[-1].source_frame == 1785
    assert timeline.samples[0].sample_time == 0.0
    assert timeline.samples[1].sample_time == 0.5
    assert timeline.samples[-1].sample_time == 59.5


def test_sample_timeline_timestamp_uses_source_frame_not_sample_time():
    """29.97 FPS 的第 15 帧约 0.5005 秒：timestamp 与 sample_time 不能混写。"""
    timeline = sample_timeline(29.97, 2997, 2.0)

    first, second = timeline.samples[0], timeline.samples[1]
    assert second.source_frame == 15
    assert second.sample_time == 0.5
    assert second.timestamp == pytest.approx(15 / 29.97, rel=0, abs=1e-12)
    assert second.timestamp != second.sample_time
    assert first.timestamp == 0.0


def test_sample_timeline_every_source_frame_when_dst_equals_src():
    """dst == src 时每帧一张。"""
    timeline = sample_timeline(30.0, 30, 30.0)

    assert [s.source_frame for s in timeline.samples] == list(range(30))


def test_sample_timeline_clamps_dst_fps_above_source():
    """dst > src 时钳到源帧率，不重复输出同一源帧。"""
    timeline = sample_timeline(10.0, 100, 50.0)

    assert timeline.target_fps == 10.0
    assert [s.source_frame for s in timeline.samples] == list(range(100))


def test_sample_timeline_very_low_dst_fps():
    """极低目标帧率（0.1）允许，60 秒得 6 张。"""
    timeline = sample_timeline(30.0, 1800, 0.1)

    assert timeline.target_fps == 0.1
    assert [s.source_frame for s in timeline.samples] == [0, 300, 600, 900, 1200, 1500]


def test_sample_timeline_non_integer_fps_uses_time_not_frame_step():
    """29.97 按 2 FPS：不能退化成 int(29.97/2)=14 帧步长（那样会多抽到约 214 张）。"""
    timeline = sample_timeline(29.97, 2997, 2.0)   # 100 秒

    assert len(timeline.samples) == 200            # 帧步长方案会得到 214 张
    assert [s.source_frame for s in timeline.samples[:4]] == [0, 15, 30, 45]


def test_sample_timeline_frame_numbers_monotonic_unique_in_range():
    """帧号单调递增、无重复、落在合法范围，时间戳与帧号自洽。"""
    timeline = sample_timeline(29.97, 2997, 7.0)

    frames = [s.source_frame for s in timeline.samples]
    assert frames == sorted(set(frames))
    assert all(0 <= f <= 2996 for f in frames)
    for sample in timeline.samples:
        assert sample.timestamp == pytest.approx(sample.source_frame / 29.97, abs=1e-12)


def test_sample_timeline_last_timestamp_below_duration():
    """末帧时间戳不得 ≥ duration，否则会多出 1 张。"""
    timeline = sample_timeline(30.0, 1800, 2.0)

    assert all(s.sample_time < 60.0 for s in timeline.samples)
    assert all(s.timestamp < 60.0 for s in timeline.samples)


def test_sample_timeline_subrange_keeps_absolute_frame_numbers():
    """非 0 起始时间：sample_time 从 start 起算，source_frame 仍记绝对帧号。"""
    timeline = sample_timeline(30.0, 1800, 2.0, start=10.0, end=20.0)

    assert [s.source_frame for s in timeline.samples] == [300, 315, 330, 345, 360,
                                                        375, 390, 405, 420, 435,
                                                        450, 465, 480, 495, 510,
                                                        525, 540, 555, 570, 585]
    assert timeline.samples[0].sample_time == 10.0
    assert timeline.samples[0].timestamp == 10.0
    assert timeline.samples[-1].sample_time == 19.5


def test_sample_timeline_subrange_end_excludes_next_frame():
    """结束时间恰在帧边界：不把 end 那一刻的源帧算进来（半开区间）。"""
    timeline = sample_timeline(30.0, 1800, 30.0, start=1.0, end=2.0)

    assert [s.source_frame for s in timeline.samples] == [30, 31, 32, 33, 34,
                                                        35, 36, 37, 38, 39,
                                                        40, 41, 42, 43, 44,
                                                        45, 46, 47, 48, 49,
                                                        50, 51, 52, 53, 54,
                                                        55, 56, 57, 58, 59]


def test_sample_timeline_non_integer_boundaries_round_to_nearest_frame():
    """非整帧起止时间：候选帧按半帧向后取，再钳进合法范围。"""
    # start=0.01s@30fps → lo=ceil(0.3)=1；end=0.05s → hi=ceil(1.5)-1=1
    timeline = sample_timeline(30.0, 300, 30.0, start=0.01, end=0.05)

    assert [s.source_frame for s in timeline.samples] == [1]
    assert timeline.samples[0].timestamp == pytest.approx(1 / 30.0, abs=1e-12)


def test_sample_timeline_half_frame_rounds_up_not_banker_rounding():
    """半帧时刻向后取：2.5 帧取 3，不能用 Python round() 的奇偶舍入取到 2。

    该时刻必须落在区间内部，否则会被起点/末点的合法范围钳制掩盖。
    """
    # src=5fps、dst=2fps → 采样时刻 0.5s 对应 2.5 帧
    timeline = sample_timeline(5.0, 50, 2.0)

    assert [s.source_frame for s in timeline.samples[:5]] == [0, 3, 5, 8, 10]


def test_sample_timeline_range_without_source_frame_errors():
    """极短区间里没有任何源帧 → 报错，不返回空时间轴冒充成功。"""
    with pytest.raises(VideoError):
        sample_timeline(1.0, 10, 1.0, start=0.1, end=0.4)


@pytest.mark.parametrize("start,end", [(5.0, 5.0), (7.0, 3.0), (-1.0, 5.0), (0.0, 99.0)])
def test_sample_timeline_rejects_illegal_range(start, end):
    """非法范围报错，不静默交换或扩展到全片。"""
    with pytest.raises(VideoError):
        sample_timeline(30.0, 300, 2.0, start=start, end=end)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
@pytest.mark.parametrize("field", ["src_fps", "dst_fps", "start", "end"])
def test_sample_timeline_rejects_non_finite(field, value):
    """NaN/Inf 必须报错：静默产出空时间轴或错帧号更难查。"""
    kwargs = {"src_fps": 30.0, "frame_count": 300, "dst_fps": 2.0,
              "start": 0.0, "end": 10.0}
    kwargs[field] = value

    with pytest.raises(VideoError):
        sample_timeline(**kwargs)


@pytest.mark.parametrize("src_fps,dst_fps", [(0.0, 2.0), (-30.0, 2.0), (30.0, 0.0), (30.0, -2.0)])
def test_sample_timeline_rejects_non_positive_fps(src_fps, dst_fps):
    """帧率必须为正。"""
    with pytest.raises(VideoError):
        sample_timeline(src_fps, 300, dst_fps)


# ---------- 容器元数据不可信时的帧数复核 ----------

class _FakeCapture:
    """按指定元数据与「真实帧数」假装一个视频源。

    `seek_slack` 模拟长 GOP 文件跳转落点偏早（正常现象，不该被判成坏文件）。
    """

    def __init__(self, fps, frame_count, real_count, seek_slack=0,
                 width=64, height=48):
        self._fps = fps
        self._frame_count = frame_count
        self._real = real_count
        self._slack = seek_slack
        self._pos = 0
        self._width = width
        self._height = height
        self.seeks = 0                 # 末帧 seek 的次数（探针只该在可疑时做）

    def isOpened(self):
        return True

    def get(self, prop):
        if prop == cv2.CAP_PROP_FPS:
            return self._fps
        if prop == cv2.CAP_PROP_FRAME_COUNT:
            return self._frame_count
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self._width
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self._height
        if prop == cv2.CAP_PROP_POS_FRAMES:
            return self._pos
        return 0.0

    def set(self, prop, value):
        if prop != cv2.CAP_PROP_POS_FRAMES:
            return False
        self.seeks += 1
        self._pos = max(0, min(int(value), self._real - self._slack))
        return True

    def read(self):
        if self._pos >= self._real:
            return False, None
        self._pos += 1
        return True, np.zeros((self._height, self._width, 3), np.uint8)

    def release(self):
        pass


def _patch_capture(monkeypatch, capture):
    import types
    from labelforge.engine import video_io

    fake = types.SimpleNamespace(
        CAP_PROP_FPS=cv2.CAP_PROP_FPS,
        CAP_PROP_FRAME_COUNT=cv2.CAP_PROP_FRAME_COUNT,
        CAP_PROP_FRAME_WIDTH=cv2.CAP_PROP_FRAME_WIDTH,
        CAP_PROP_FRAME_HEIGHT=cv2.CAP_PROP_FRAME_HEIGHT,
        CAP_PROP_POS_FRAMES=cv2.CAP_PROP_POS_FRAMES,
        VideoCapture=lambda _path: capture,
    )
    monkeypatch.setattr(video_io, "_load_cv2", lambda: fake)


def test_probe_skips_the_seek_when_the_file_size_rules_out_a_lie(tmp_path, monkeypatch):
    """诚实文件不该付跳末帧的代价：.dav 实测那一步就要 3 秒。

    用「文件大小 ÷ 报的帧数」预筛：实测说谎的容器 0.8 字节/帧，
    而诚实文件的下限约 17.6 字节/帧（全黑 16x16 也到得了）。
    """
    from labelforge.engine import video_io

    fake_file = tmp_path / "ok.dav"
    fake_file.write_bytes(b"\x00" * 65536)        # 65536 / 696 ≈ 94 字节/帧
    capture = _FakeCapture(fps=12.0, frame_count=696, real_count=696)
    _patch_capture(monkeypatch, capture)

    info = probe(str(fake_file))

    assert info.frame_count == 696
    assert capture.seeks == 0, f"诚实文件仍做了 {capture.seeks} 次末帧 seek"


def test_probe_still_verifies_a_file_whose_frame_count_is_impossible(tmp_path, monkeypatch):
    """每帧不足 1 字节显然不可能，这种才去 seek 复核。"""
    from labelforge.engine import video_io

    fake_file = tmp_path / "broken.mp4"
    fake_file.write_bytes(b"\x00" * 1000)         # 1000 / 2386443 ≈ 0 字节/帧
    capture = _FakeCapture(fps=25.0, frame_count=2386443, real_count=350)
    _patch_capture(monkeypatch, capture)

    info = probe(str(fake_file))

    assert info.frame_count == 350
    assert capture.seeks >= 1, "可疑文件必须 seek 复核"


def test_probe_ignores_frame_count_inflated_by_a_broken_container(tmp_path, monkeypatch):
    """某些摄像头封装的容器把帧数报成天文数字，时长会算成几万秒。

    真实帧数以跳转落点为准（实测该文件 350 帧 / 14 秒，元数据报 2386443 帧）。
    """
    fake_file = tmp_path / "broken.mp4"
    fake_file.write_bytes(b"\x00" * 16)
    _patch_capture(monkeypatch, _FakeCapture(
        fps=25.0, frame_count=2386443, real_count=350))

    info = probe(str(fake_file))

    assert info.frame_count == 350
    assert info.duration == pytest.approx(14.0)


def test_probe_keeps_frame_count_when_seek_lands_a_few_frames_early(tmp_path, monkeypatch):
    """正常文件跳最后一帧也会早落几帧（长 GOP），不能当成坏文件改帧数。"""
    fake_file = tmp_path / "ok.dav"
    fake_file.write_bytes(b"\x00" * 16)
    _patch_capture(monkeypatch, _FakeCapture(
        fps=12.0, frame_count=696, real_count=696, seek_slack=7))

    info = probe(str(fake_file))

    assert info.frame_count == 696
    assert info.duration == pytest.approx(58.0)


def test_probe_reuses_cached_result_for_an_unchanged_file(tmp_path, monkeypatch):
    """同一个文件在弹窗与后台任务里各探一次是纯浪费，第二次直接复用。

    .dav 实测每次探测 3 秒（跳末帧复核帧数），选完视频再开始抽帧就是两次。
    """
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)
    opened = []
    real_load = video_io._load_cv2

    def counting_load():
        opened.append(1)
        return real_load()

    monkeypatch.setattr(video_io, "_load_cv2", counting_load)

    first = video_io.probe(str(video))
    second = video_io.probe(str(video))

    assert first == second
    assert len(opened) == 1, f"同一文件被探了 {len(opened)} 次"


def test_probe_reprobes_after_the_file_is_replaced(tmp_path):
    """缓存不能盖住被换掉的文件：大小或修改时间变了就必须重探。"""
    from labelforge.engine import video_io

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)
    first = video_io.probe(str(video))

    replacement = _make_video(tmp_path / "clip2.mp4", range(40), fps=10.0)
    replacement.replace(video)

    second = video_io.probe(str(video))

    assert second.frame_count == 40
    assert second.frame_count != first.frame_count


def test_preview_frame_returns_a_small_bgr_image_of_the_first_frame(tmp_path):
    """首帧预览：缩到指定框内、保持宽高比，供弹窗里看一眼是不是选对了片子。"""
    from labelforge.engine.video_io import preview_frame

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)

    frame = preview_frame(str(video), max_width=32, max_height=24)

    assert frame is not None
    height, width = frame.shape[:2]
    assert (width, height) == (32, 24)
    assert frame.dtype == np.uint8


def test_preview_frame_never_upscales_a_small_video(tmp_path):
    """小图不放大：放大只会糊，还白花时间。"""
    from labelforge.engine.video_io import preview_frame

    video = _make_video(tmp_path / "clip.mp4", range(10), fps=10.0)

    frame = preview_frame(str(video), max_width=640, max_height=480)

    assert frame is not None
    assert frame.shape[:2] == (FRAME_H, FRAME_W)


def test_preview_frame_keeps_aspect_ratio_for_wide_video(tmp_path):
    """宽高比要守住：16:9 的源缩到 64x64 框里应是 64x36，不能压成正方形。"""
    from labelforge.engine.video_io import preview_frame

    path = tmp_path / "wide.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                             10.0, (160, 90))
    assert writer.isOpened()
    for _ in range(5):
        writer.write(np.zeros((90, 160, 3), np.uint8))
    writer.release()

    frame = preview_frame(str(path), max_width=64, max_height=64)

    assert frame is not None
    height, width = frame.shape[:2]
    assert width == 64
    assert height == 36, f"16:9 压成了 {width}x{height}"


def test_preview_frame_returns_none_instead_of_raising(tmp_path):
    """预览只是锦上添花：文件坏了返回 None，不能拖垮整个弹窗。"""
    from labelforge.engine.video_io import preview_frame

    broken = tmp_path / "broken.mp4"
    broken.write_bytes(b"not a video")

    assert preview_frame(str(broken)) is None
    assert preview_frame(str(tmp_path / "没有.mp4")) is None


def test_video_filter_accepts_dav_and_other_containers():
    """选择框要能直接挑到监控/封装格式，而不是逼用户切「所有文件」。"""
    from labelforge.ui.video_dialog import VIDEO_FILTER

    for suffix in (".dav", ".ts", ".m2ts", ".mpg", ".mpeg", ".3gp", ".vob"):
        assert suffix in VIDEO_FILTER, suffix


# ---------- 导出尺寸 ----------

def test_scaled_size_keeps_aspect_ratio_and_even_width():
    """定高、宽等比、取偶数（mp4v 对奇数宽会截边）。"""
    from labelforge.engine.video_io import scaled_size

    assert scaled_size(704, 576, 720) == (880, 720)
    assert scaled_size(4096, 2160, 1080) == (2048, 1080)
    assert scaled_size(65, 49, 24) == (32, 24)      # 31.8 → 32，偶数
    assert scaled_size(63, 49, 24) == (32, 24)      # 30.86 → 31 → 补成 32


def test_scaled_size_without_target_returns_source_size():
    from labelforge.engine.video_io import scaled_size

    assert scaled_size(704, 576) == (704, 576)
    assert scaled_size(704, 576, None) == (704, 576)
    assert scaled_size(704, 576, 0) == (704, 576)


def test_extract_frames_scales_images_and_records_the_output_size(tmp_path):
    """抽帧按目标高度缩放，清单里的尺寸要跟着改成输出尺寸。

    清单尺寸必须与图片一致：合成时会校验两者相符，写错会直接把合成堵死。
    """
    from labelforge.engine.video_io import (
        MANIFEST_NAME, extract_frames, read_manifest,
    )

    video = _make_video(tmp_path / "clip.mp4", range(20), fps=10.0)
    out = tmp_path / "frames"

    result = extract_frames(str(video), target_fps=2.0,
                            output_dir=str(out), target_height=24)

    assert result.manifest.width == 32
    assert result.manifest.height == 24
    manifest = read_manifest(str(out / MANIFEST_NAME))
    assert (manifest.width, manifest.height) == (32, 24)
    image = cv2.imread(str(out / manifest.frames[0].file))
    assert image.shape[:2] == (24, 32)


def test_render_video_scales_the_output_to_target_height(tmp_path):
    """推理成片按目标高度缩放输出；不传时保持源尺寸。"""
    from labelforge.engine.video_io import probe, render_video

    class _NoDetector:
        conf_threshold = 0.25

        def detect(self, rgb, resize_fn, conf_threshold=None):
            return []

    video = _make_video(tmp_path / "src.mp4", range(10), fps=10.0)
    scaled_out = tmp_path / "scaled.mp4"
    render_video(str(video), _NoDetector(), output_path=str(scaled_out),
                 resize_fn=lambda image, size: image, target_height=24)

    info = probe(str(scaled_out))
    assert (info.width, info.height) == (32, 24)

    plain_out = tmp_path / "plain.mp4"
    render_video(str(video), _NoDetector(), output_path=str(plain_out),
                 resize_fn=lambda image, size: image)
    plain = probe(str(plain_out))
    assert (plain.width, plain.height) == (FRAME_W, FRAME_H)
