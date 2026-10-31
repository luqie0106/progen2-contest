"""Read-only target ELF/header inventory; no Torch import or library calls."""
import json, os, re, shutil, subprocess
from pathlib import Path
ROOT=Path('/opt/dtk-25.04')
SYMBOLS=('rocblas_gemm_ex_get_solutions_by_type','rocblas_gemm_ex_get_solutions','rocblas_gemm_ex','rocblas_sgemm','rocblas_get_version_string','hipblasSgemm','hipblasLtMatmul')
def command(args):
 if not shutil.which(args[0]):return dict(status='tool_unavailable',argv=args)
 p=subprocess.run(args,text=True,stdout=subprocess.PIPE,stderr=subprocess.PIPE)
 return dict(status='ok' if p.returncode==0 else 'command_failed',argv=args,returncode=p.returncode,stdout=p.stdout,stderr=p.stderr)
result=dict(root=str(ROOT),root_exists=ROOT.exists(),libraries=[],headers=[],version_headers=[],header_read_errors=[])
for name in ('librocblas.so.4.1','libhipblas.so.2.1','libhipblaslt.so.0.6'):
 p=ROOT/'lib'/name;r=dict(requested=str(p),lexists=os.path.lexists(p),exists=p.exists(),symlink=p.is_symlink(),link_target=os.readlink(p) if p.is_symlink() else None,realpath=str(p.resolve()))
 if not p.exists():r['status']='broken_symlink' if r['lexists'] else 'path_missing';result['libraries'].append(r);continue
 r['link_chain']=[]
 q=p
 while q.is_symlink():
  r['link_chain'].append(dict(path=str(q),target=os.readlink(q)))
  q=(q.parent/os.readlink(q)).absolute()
 r['package_owners']=[command([tool,'-qf',str(p.resolve())]) if tool=='rpm' else command([tool,'-S',str(p.resolve())]) for tool in ('rpm','dpkg-query') if shutil.which(tool)]
 r['status']='present';r['elf_notes']=command(['readelf','-n',str(p)]);r['dynamic_section']=command(['readelf','-d',str(p)])
 # Independently retain nm and readelf failures, not silently replace one with the other.
 for field,args in [('nm_dynamic',['nm','-D','--defined-only',str(p)]),('readelf_symbols',['readelf','--wide','-Ws',str(p)])]:
  x=command(args)
  if 'stdout' in x:
   lines=x.pop('stdout').splitlines();table='dynamic defined symbols' if field=='nm_dynamic' else 'unknown'
   matches=[]
   for line in lines:
    if line.startswith('Symbol table '):table=line
    if any(re.search(r'\b'+re.escape(n)+r'(?:@|\b)',line) for n in SYMBOLS):matches.append(dict(table=table,line=line))
   x['matching_lines']=matches;x['total_lines']=len(lines)
  r[field]=x
 r['symbol_classification_note']='Use nm defined output and readelf .dynsym GLOBAL/WEAK DEFAULT defined entries to confirm exports. UND is dependency only; .symtab alone is not dynamic export. Empty successful output != unavailable tool; hidden/local symbols are not callable dynamic exports.'
 result['libraries'].append(r)
# Restrict walk to target include directories; capture declarations and surrounding context.
include=ROOT/'include'
result['include_exists']=include.exists()
header_paths=[]
seen_dirs=set()
for folder,dirs,files in os.walk(include,followlinks=True):
 real=os.path.realpath(folder)
 if real in seen_dirs:
  dirs[:]=[];continue
 seen_dirs.add(real)
 header_paths.extend(Path(folder)/name for name in files)
if include.exists():
 for p in sorted(header_paths):
  if not p.is_file() or p.suffix not in ('.h','.hpp') or not any(s in str(p).lower() for s in ('rocblas','hipblas')):continue
  try:s=p.read_text(errors='replace')
  except OSError as e:result['header_read_errors'].append(dict(path=str(p),error=str(e)));continue
  if 'version' in p.name.lower():result['version_headers'].append(dict(path=str(p),text=s))
  hits=[m for m in re.finditer(r'rocblas_gemm_ex_get_solutions(?:_by_type)?\s*\(|rocblas_gemm_ex\s*\(|rocblas_get_version_string\s*\(',s)]
  if hits:
   contexts=[]
   for m in hits:
    end=s.find(';',m.end());end=min(len(s),m.end()+7000) if end<0 else end+1
    contexts.append(dict(line=s.count('\n',0,m.start())+1,text=s[max(0,m.start()-250):end]))
   result['headers'].append(dict(path=str(p),matches=contexts))
result['interpretation']='SONAME and filename do not establish full package/API version. A missing dynamic export does not prove no hidden/static implementation. Target headers and symbols must agree before ctypes/extension calls; no ABI assumed here.'
print(json.dumps(result,indent=2))
