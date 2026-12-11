# 按图并行跑一件读盘工作，并支持中途放弃。

import concurrent.futures

DEFAULT_WORKERS = 8


def scan_images(image_paths, work, on_result, is_interrupted=None,
                max_workers=DEFAULT_WORKERS):
    # 对每张图跑 `work`，按完成顺序调用 `on_result`。
    if not image_paths:
        return False

    pool = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    interrupted = False
    try:
        futures = [pool.submit(work, i, p) for i, p in enumerate(image_paths)]
        for future in concurrent.futures.as_completed(futures):
            if is_interrupted is not None and is_interrupted():
                interrupted = True
                break
            on_result(future.result())
    finally:
        pool.shutdown(wait=not interrupted, cancel_futures=interrupted)
    return interrupted