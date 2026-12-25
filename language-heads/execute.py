import os
from pathlib import Path

import nbformat
from ipykernel.inprocess.manager import InProcessKernelManager
from IPython.utils.capture import capture_output

path = Path(os.getenv("NOTEBOOK", "Gaperon.ipynb"))
nb = nbformat.read(path, as_version=4)
km = InProcessKernelManager()
km.start_kernel()
number = 0
for cell in nb.cells:
    if cell.cell_type != 'code':
        continue
    number += 1
    with capture_output() as captured:
        result = km.kernel.shell.run_cell(cell.source, store_history=True)
    result.raise_error()
    cell.execution_count = number
    cell.outputs = []
    for name in ('stdout', 'stderr'):
        text = getattr(captured, name)
        if text:
            cell.outputs.append(nbformat.v4.new_output('stream', name=name, text=text))
    for obj in captured.outputs:
        cell.outputs.append(nbformat.v4.new_output('display_data', data=obj.data, metadata=obj.metadata))
km.shutdown_kernel()
nbformat.validate(nb)
expected = {'Gaperon.ipynb': 2, 'Followup.ipynb': 5, 'Competence.ipynb': 1}
assert sum('image/png' in o.get('data', {}) for c in nb.cells for o in c.get('outputs', [])) == expected[path.name]
if os.getenv('SMOKE') != '1':
    nbformat.write(nb, path)
print('Executed', number, 'cells')
