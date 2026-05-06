import inspect
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))


def print_module_info(module, module_name: str) -> None:
    print("=" * 80)
    print(module_name)
    print("=" * 80)

    functions = []

    for name, obj in inspect.getmembers(module):
        if inspect.isfunction(obj):
            functions.append((name, obj))

    for name, func in functions:
        try:
            signature = inspect.signature(func)
        except Exception:
            signature = "(signature unavailable)"

        print(f"{name}{signature}")

    print()


def main() -> None:
    import data_loader
    import metrics

    print_module_info(data_loader, "data_loader.py functions")
    print_module_info(metrics, "metrics.py functions")

    print("=" * 80)
    print("Important checks")
    print("=" * 80)

    print("metrics.evaluate exists:", hasattr(metrics, "evaluate"))
    print("data_loader.build_subset exists:", hasattr(data_loader, "build_subset"))

    if hasattr(metrics, "evaluate"):
        print("metrics.evaluate signature:", inspect.signature(metrics.evaluate))

    if hasattr(data_loader, "build_subset"):
        print("data_loader.build_subset signature:", inspect.signature(data_loader.build_subset))


if __name__ == "__main__":
    main()