import sys
cmd, rest = (sys.argv[1] if len(sys.argv) > 1 else 'help'), sys.argv[2:]
if cmd == 'predict':
    from .predict import main; main(rest)
elif cmd in ('forest', 'cnn'):
    from . import run; {'forest': run.run_forest, 'cnn': run.run_cnn}[cmd]()
elif cmd == 'report':
    import runpy; runpy.run_module('lineshape_ml.report', run_name='__main__')
else:
    print('usage: python -m lineshape_ml [forest | cnn | report | predict <noisy folder>]')
