"""MLX 메모리 상한을 걸고 모듈/스크립트를 실행하는 래퍼 (#19: 학습 중 다른 앱 멈춤 방지).
사용: python scripts/mlx_limited.py --mem-gb 10 --cache-gb 2 -m mlx_vlm.train ...
      python scripts/mlx_limited.py --mem-gb 10 --cache-gb 2 scripts/eval_qa.py ...
"""
import runpy, sys

import mlx.core as mx

args = sys.argv[1:]
mem, cache = 10, 2
while args and args[0] in ("--mem-gb", "--cache-gb"):
    if args[0] == "--mem-gb": mem = float(args[1])
    else: cache = float(args[1])
    args = args[2:]
mx.set_memory_limit(int(mem * 2**30))   # 넘으면 할당 대기/정리 → 시스템 스왑 폭주 방지
mx.set_cache_limit(int(cache * 2**30))  # 해제된 버퍼 캐시가 수십 GB까지 커지는 것 방지
if args[0] == "-m":
    sys.argv = [args[1]] + args[2:]
    runpy.run_module(args[1], run_name="__main__", alter_sys=True)
else:
    sys.argv = args
    runpy.run_path(args[0], run_name="__main__")
