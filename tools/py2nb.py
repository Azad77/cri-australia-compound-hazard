"""Convert a percent-format script (# %% / # %% [markdown]) to .ipynb."""
import sys, nbformat as nbf, re
src=open(sys.argv[1],encoding='utf-8').read(); out=sys.argv[2]
nb=nbf.v4.new_notebook(); nb.metadata['kernelspec']={'name':'python3','display_name':'Python 3','language':'python'}
for blk in re.split(r'^# %%', src, flags=re.M)[1:]:
    head,_,body=blk.partition('\n')
    if '[markdown]' in head:
        md='\n'.join(l[2:] if l.startswith('# ') else l.lstrip('#') for l in body.strip('\n').split('\n'))
        nb.cells.append(nbf.v4.new_markdown_cell(md))
    else:
        nb.cells.append(nbf.v4.new_code_cell(body.strip('\n')))
nbf.write(nb,out); print('wrote',out,len(nb.cells),'cells')
