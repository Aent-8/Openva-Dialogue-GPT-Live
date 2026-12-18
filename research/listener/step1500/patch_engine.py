"""Write an opt-in copy of the original realtime engine; never edit the source."""
import argparse
import ast
from pathlib import Path


def patch(source):
    load = '    app.load_dystream_model()'
    call = 'out1 = model.one_clip_only_inference_cuda_graph('
    if source.count(load) != 1 or source.count(call) != 1:
        raise ValueError('Unsupported engine: expected one model load and one motion call')
    tree = ast.parse(source)
    worker = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'motion_worker')
    worker_source = ast.get_source_segment(source, worker)
    if 'output_metadata[generated_idx - produced_start]' in worker_source:
        mode = 'output_metadata[generated_idx - produced_start]["mode"]'
    elif any(isinstance(n, ast.Name) and n.id == 'current_mode' for n in ast.walk(worker)):
        mode = 'current_mode'
    else:
        raise ValueError('Unsupported role metadata; refusing to guess')
    source = source.replace(load, load + '\n    from openva1500.inference import install_loaded_app\n    install_loaded_app(app)')
    source = source.replace(call, 'out1 = _openva1500_role_call(model, ' + mode + ', ')
    # A top-level import also works in multiprocessing spawn children.
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    imports = [n for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))]
    lines.insert(imports[-1].end_lineno, '\nfrom openva1500.inference import role_call as _openva1500_role_call\n')
    result = ''.join(lines)
    compile(result, '<step1500-engine>', 'exec')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--engine', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    args = p.parse_args()
    if args.engine.resolve() == args.output.resolve() or args.output.exists():
        p.error('Output must be a new file, distinct from the original engine')
    args.output.write_text(patch(args.engine.read_text()))
    print(args.output.resolve())
