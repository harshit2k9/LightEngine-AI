"""Command line interface for Light Engine AI (`lightengine`)."""

from __future__ import annotations

import argparse
import json
import sys

from ._version import __version__


def _cmd_predict(args) -> int:
    from .engine import get_classifier

    clf = get_classifier(args.model_dir)
    results = []
    failed = 0
    for path in args.images:
        try:
            res = clf.predict(path, use_tta=not args.no_tta,
                              include_thumbnail=False)
        except Exception as exc:
            failed += 1
            if args.json:
                results.append({"filename": path, "error": str(exc)})
            else:
                print(f"{path}: ERROR {exc}", file=sys.stderr)
            continue
        results.append(res)
        if not args.json:
            print(f"{path}: {res['prediction']} "
                  f"(confidence {res['confidence']:.2%}, {res['confidence_level']})")
            if args.top_k > 1:
                probs = sorted(res["probabilities"].items(),
                               key=lambda kv: kv[1], reverse=True)[:args.top_k]
                for name, p in probs:
                    print(f"    {name:<20} {p:.4f}")
    if args.json:
        payload = results[0] if len(results) == 1 else results
        print(json.dumps(payload, indent=2))
    return 1 if failed else 0


def _cmd_serve(args) -> int:
    try:
        from .webapp import create_app
    except ImportError:
        print("The web dashboard needs Flask. Install it with:\n"
              "    pip install 'lightengine-ai[web]'", file=sys.stderr)
        return 1
    app = create_app(model_dir=args.model_dir)
    app.run(host=args.host, port=args.port, debug=args.debug)
    return 0


def _cmd_train(args) -> int:
    from . import dataset as D

    meta = D.train_and_save(per_class=args.per_class, hidden=args.hidden,
                            depth=args.depth, epochs=args.epochs,
                            verbose=not args.quiet, model_dir=args.output)
    summary = {k: v for k, v in meta.items() if k != "history"}
    print(json.dumps(summary, indent=2))
    return 0


def _cmd_info(args) -> int:
    from .engine import get_classifier

    clf = get_classifier(args.model_dir)
    info = clf.info()
    info["version"] = __version__
    if args.json:
        print(json.dumps(info, indent=2))
    else:
        print(f"Light Engine AI {__version__}")
        for key in ("classes", "feature_dim", "hidden", "depth", "params",
                    "accuracy", "model_dir"):
            print(f"{key:>12}: {info.get(key)}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="lightengine",
        description="Low-memory NumPy image classification toolkit.",
    )
    parser.add_argument("--version", action="version",
                        version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("predict", help="classify one or more image files")
    p.add_argument("images", nargs="+", metavar="IMAGE")
    p.add_argument("--json", action="store_true", help="print JSON output")
    p.add_argument("--no-tta", action="store_true",
                   help="skip test-time augmentation (faster)")
    p.add_argument("--top-k", type=int, default=1,
                   help="number of class probabilities to print")
    p.add_argument("--model-dir", default=None, help="directory with model artefacts")
    p.set_defaults(func=_cmd_predict)

    p = sub.add_parser("serve", help="start the web dashboard (needs Flask)")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=5000)
    p.add_argument("--debug", action="store_true")
    p.add_argument("--model-dir", default=None, help="directory with model artefacts")
    p.set_defaults(func=_cmd_serve)

    p = sub.add_parser("train", help="train a new model on synthetic shapes")
    p.add_argument("--per-class", type=int, default=400)
    p.add_argument("--hidden", type=int, default=192)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--epochs", type=int, default=120)
    p.add_argument("--output", default=None,
                   help="output directory (default: $LIGHTENGINE_MODEL_DIR or user cache)")
    p.add_argument("--quiet", action="store_true")
    p.set_defaults(func=_cmd_train)

    p = sub.add_parser("info", help="show model details")
    p.add_argument("--json", action="store_true")
    p.add_argument("--model-dir", default=None, help="directory with model artefacts")
    p.set_defaults(func=_cmd_info)
    return parser


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
