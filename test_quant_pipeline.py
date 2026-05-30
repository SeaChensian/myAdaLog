# python
import argparse
from test_quant import main

def test_main_help_runs():
    # 构造一个只调用 `--help` 的参数，验证脚本能正常解析参数
    parser = argparse.ArgumentParser(parents=[test_quant.get_args_parser()])
    # 这里只是示例：实际可以测试你关心的逻辑，比如 `get_args_parser`、`seed_all` 等
    args = parser.parse_args(["--model", "deit_small", "--device", "cpu"])
    assert args.model == "deit_small"
