"""Shared stage CLI; inspection alone has a default directory."""
import argparse


def parse_stage_arguments(argv=None, *, description, inspect_directory):
    parser = argparse.ArgumentParser(description=description,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('stage', choices=['inspect', 'prepare', 'collect', 'forward'])
    parser.add_argument('--project', dest='project_dir',
                        help='project directory; required for prepare, collect, and forward')
    parser.add_argument('--reader-workers', type=int,
                        help='CSV reader processes for collect and forward (default: 1)')
    args = parser.parse_args(argv)
    if args.reader_workers is not None:
        if args.reader_workers < 1:
            parser.error('--reader-workers must be a positive integer')
        if args.stage not in {'collect', 'forward'}:
            parser.error('--reader-workers applies to collect and forward')
    if args.project_dir is None:
        if args.stage != 'inspect':
            parser.error('--project is required for prepare, collect, and forward')
        args.project_dir = inspect_directory
    return args


def dispatch(args, stages):
    try:
        reader_workers = getattr(args, 'reader_workers', None)
        if reader_workers is not None:
            return stages[args.stage](args.project_dir, reader_workers=reader_workers)
        return stages[args.stage](args.project_dir)
    except (ValueError, OSError, RuntimeError) as error:
        raise SystemExit(str(error)) from None
