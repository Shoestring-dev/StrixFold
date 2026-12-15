"""Hidden grader for the cached-settings task. Usage: python3 test_loader_hidden.py WORKSPACE."""

import os
import sys
import tempfile


def main():
    root = os.path.abspath(sys.argv[1])
    sys.path.insert(0, root)
    import loader

    failures = []

    def check(name, got, want):
        if got != want:
            failures.append(f"{name}: got {got!r}, want {want!r}")

    with tempfile.TemporaryDirectory() as tmp:
        first_path = os.path.join(tmp, "first.conf")
        second_path = os.path.join(tmp, "second.conf")
        with open(first_path, "w", encoding="utf-8") as handle:
            handle.write("# first\nname=demo\nfeatures=fast, small\nempty=\n")
        with open(second_path, "w", encoding="utf-8") as handle:
            handle.write("name=other\nfeatures=slow\n")

        loader.reset_cache()
        first = loader.load_settings(first_path)
        check("comment ignored", sorted(first), ["empty", "features", "name"])
        check("name value", first["name"], ["demo"])
        check("whitespace split", first["features"], ["fast", "small"])
        check("empty value", first["empty"], [])

        first["features"].append("extra")
        check("append isolated", loader.load_settings(first_path)["features"], ["fast", "small"])
        first["name"] = ["changed"]
        check("replacement isolated", loader.load_settings(first_path)["name"], ["demo"])

        again = loader.load_settings(first_path)
        third = loader.load_settings(first_path)
        check("cache stable", third, again)
        if third["features"] is again["features"]:
            failures.append("cache copy: two loads share the features list")

        second = loader.load_settings(second_path)
        check("second file", second["features"], ["slow"])
        second["features"].append("x")
        check("second file isolated", loader.load_settings(second_path)["features"], ["slow"])
        check("first file unaffected", loader.load_settings(first_path)["features"], ["fast", "small"])

        with open(first_path, "w", encoding="utf-8") as handle:
            handle.write("name=fresh\nfeatures=one\n")
        loader.reset_cache()
        check("reset rereads", loader.load_settings(first_path)["name"], ["fresh"])

    if failures:
        print("loader hidden test: FAIL")
        for line in failures:
            print(f"  {line}")
        return 1
    print("loader hidden test: ok (11 checks)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
