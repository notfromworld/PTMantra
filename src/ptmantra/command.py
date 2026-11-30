"""Command-line inference for the frozen PTMantra study models."""
import argparse
from collections import defaultdict
from contextlib import nullcontext
import csv
from io import StringIO
from itertools import islice
from pathlib import Path
import sys

import torch

from . import _uniprot
from .coupling import Coupling
from .predict import DEFAULT_MODEL_DIR, Registry, normalise_ptm, sequence_text


def fasta_records(stream):
    name, parts = None, []
    seen=set()
    for line in stream:
        line=line.strip()
        if not line:
            continue
        if line.startswith('>'):
            if name is not None:
                yield name,sequence_text(''.join(parts))
            ids=line[1:].split()
            if not ids or ids[0] in seen:
                raise ValueError('FASTA identifiers must be nonempty and unique')
            name,parts=ids[0],[]
            seen.add(name)
        elif name is None:
            raise ValueError('Expected a FASTA header before its sequence')
        else:
            parts.append(line)
    if name is None:
        raise ValueError('No FASTA records found')
    yield name,sequence_text(''.join(parts))


class Inputs:
    def __init__(self, fasta=None):
        with (Path(fasta).open(encoding='utf-8-sig') if fasta else nullcontext()) as stream:
            self.records=dict(fasta_records(stream)) if stream else {}
        self.cache={}

    def get_accession(self, accession):
        accession=accession.strip().upper()
        if accession not in self.cache:
            _, text=_uniprot.fetch(accession)
            (_,sequence),=fasta_records(StringIO(text))
            self.cache[accession]=sequence
        return self.cache[accession]

    def for_row(self,row):
        name,acc=(row.get(key,'').strip() for key in ('id','uniprot'))
        if bool(name)==bool(acc):
            raise ValueError('Supply exactly one id or uniprot in each input row')
        if acc:
            return acc.upper(),self.get_accession(acc)
        if name not in self.records:
            raise ValueError(f'FASTA record {name!r} was not supplied')
        return name,self.records[name]


def read_requests(path, columns):
    with Path(path).open(encoding='utf-8-sig',newline='') as stream:
        reader=csv.DictReader(stream,delimiter='\t')
        headers=set(reader.fieldnames or ())
        if not set(columns)<=headers or not headers & {'id','uniprot'}:
            raise ValueError('TSV requires '+', '.join(columns)+' and either id or uniprot')
        for row in reader:
            if None in row or any(value is None for value in row.values()):
                raise ValueError(f'Invalid TSV column count at line {reader.line_num}')
            yield row


def positions_arg(text):
    if text is None:
        return None
    try:
        return [int(item) for item in text.split(',')]
    except ValueError as exc:
        raise ValueError('Positions must be comma-separated one-based integers') from exc


def site_rows(args, registry):
    source=Inputs(args.fasta)
    if args.command=='batch-sites':
        rows=read_requests(args.requests,('ptm','position'))
        while batch:=list(islice(rows,args.batch_size)):
            grouped=defaultdict(list)
            for index,row in enumerate(batch):
                name,seq=source.for_row(row)
                grouped[normalise_ptm(row['ptm']),name,seq].append((index,int(row['position'])))
            scored=[None]*len(batch)
            for (model,name,seq),selection in sorted(grouped.items()):
                results=score_sites(registry,name,seq,model,[p for _,p in selection],args.fold)
                for (index,_),result in zip(selection,results,strict=True):
                    scored[index]=result
            yield from scored
        return
    if args.sequence:
        records={'sequence':sequence_text(args.sequence)}
    elif args.uniprot:
        records={acc.upper():source.get_accession(acc) for acc in args.uniprot}
    else:
        records=source.records
    models=sorted(registry.specs) if args.ptm==['all'] else [normalise_ptm(k) for k in args.ptm]
    positions=positions_arg(args.positions)
    if positions is not None and len(models)!=1:
        raise ValueError('Choose one PTM when requesting explicit positions')
    # Group by model to reuse the loaded ensemble across FASTA records.
    for model in dict.fromkeys(models):
        for name,seq in records.items():
            yield from score_sites(registry,name,seq,model,positions,args.fold)


def score_sites(registry, name, seq, model, positions, fold):
    for prediction in registry.scan(model,seq,positions,fold):
        p=prediction.probability
        yield (name,model,prediction.position,prediction.residue,f'{p:.9f}',int(p>=.5),fold)


def pair_rows(args,registry):
    source=Inputs(args.fasta)
    model=Coupling(registry)
    names, requests=[],[]

    def output():
        for name,(pair,score) in zip(names,model.score(requests),strict=True):
            left,right=pair.left,pair.right
            yield (name,left.ptm,left.position,left.residue,int(not left.reason),
                   right.ptm,right.position,right.residue,int(not right.reason),pair.distance,
                   f'{score:.9f}',int(score>=model.threshold),f'{model.threshold:.12f}')

    if args.requests:
        for row in read_requests(args.requests,('ptm1','position1','ptm2','position2')):
            name,seq=source.for_row(row)
            names.append(name)
            requests.append((seq,row['ptm1'],int(row['position1']),row['ptm2'],int(row['position2'])))
            if len(requests)==args.batch_size:
                yield from output()
                names.clear()
                requests.clear()
    else:
        if args.ptm1 is None or args.position1 is None or args.ptm2 is None or args.position2 is None:
            raise ValueError('Supply both endpoint PTMs and positions for single-pair prediction')
        if args.sequence:
            name,seq='sequence',sequence_text(args.sequence)
        elif args.uniprot:
            name,seq=args.uniprot.upper(),source.get_accession(args.uniprot)
        elif args.fasta and len(source.records)==1:
            (name,seq),=source.records.items()
        else:
            raise ValueError('Supply one protein sequence or use a pair batch TSV with FASTA IDs')
        names.append(name)
        requests.append((seq,args.ptm1,args.position1,args.ptm2,args.position2))
    if requests:
        yield from output()


def execution_options(p):
    p.add_argument('--model-dir',type=Path,default=DEFAULT_MODEL_DIR)
    p.add_argument('--device',default='auto',help='auto, cpu, cuda or cuda:0')
    p.add_argument('--batch-size',type=int,default=128)
    p.add_argument('--threads',type=int,default=2,help='PyTorch CPU threads')
    p.add_argument('-o','--output',type=Path,help='TSV output. Default stdout.')


def parser():
    cli=argparse.ArgumentParser(prog='ptmantra',description=__doc__)
    sub=cli.add_subparsers(dest='command',required=True)
    ls=sub.add_parser('list-models',help='List the 20 predictors and eligible residues')
    ls.add_argument('--model-dir',type=Path,default=DEFAULT_MODEL_DIR)
    fetch=sub.add_parser('fetch',help='Fetch the FASTA of one or more UniProtKB accessions')
    fetch.add_argument('accessions',nargs='+')
    fetch.add_argument('-o','--output',type=Path)
    p=sub.add_parser('predict',help='Scan eligible residues or score specific sites')
    execution_options(p)
    form=p.add_mutually_exclusive_group(required=True)
    form.add_argument('--fasta',type=Path)
    form.add_argument('--sequence')
    form.add_argument('--uniprot',nargs='+')
    p.add_argument('--ptm',nargs='+',required=True,help='Predictor ID, multiple IDs, or all')
    p.add_argument('--positions',help='Comma-separated one-based positions')
    p.add_argument('--fold',type=int,default=1)
    p=sub.add_parser('batch-sites',help='Score mixed PTMs and positions from a TSV')
    execution_options(p)
    p.add_argument('--requests',type=Path,required=True)
    p.add_argument('--fasta',type=Path,help='Protein sequences for rows with an id')
    p.add_argument('--fold',type=int,default=1)
    p=sub.add_parser('couple',help='Score one PTM pair or a batch of candidate pairs')
    execution_options(p)
    p.add_argument('--fasta',type=Path)
    choice=p.add_mutually_exclusive_group()
    choice.add_argument('--requests',type=Path)
    choice.add_argument('--sequence')
    choice.add_argument('--uniprot')
    for i in (1,2):
        p.add_argument(f'--ptm{i}')
        p.add_argument(f'--position{i}',type=int)
    return cli


def main():
    cli=parser()
    args=cli.parse_args()
    try:
        if args.command=='list-models':
            registry=Registry(args.model_dir,'cpu')
            for key,spec in sorted(registry.specs.items()):
                print(key,spec['name'],spec['residues'],','.join(spec['folds']),sep='\t')
            return
        target=getattr(args,'output',None)
        paths=[getattr(args,key,None) for key in ('fasta','requests')]
        if target and any(p and p.resolve()==target.resolve() for p in paths):
            raise ValueError('Output and input paths must differ')
        if args.command=='fetch':
            output=''.join(_uniprot.fetch(acc)[1].rstrip()+'\n' for acc in dict.fromkeys(args.accessions))
            if target:
                target.write_text(output)
            else:
                print(output,end='')
            return
        if args.threads < 1:
            raise ValueError('Threads must be positive')
        torch.set_num_threads(args.threads)
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        registry=Registry(args.model_dir,args.device,args.batch_size)
        if args.command=='couple':
            headers=('protein_id','ptm1','position1','residue1','native1','ptm2','position2','residue2',
                     'native2','distance','score','call','threshold')
            rows=pair_rows(args,registry)
        else:
            headers=('protein_id','ptm','position','residue','probability','call_at_0_5','fold')
            rows=site_rows(args,registry)
        with (target.open('w',encoding='utf-8',newline='') if target else nullcontext(sys.stdout)) as stream:
            writer=csv.writer(stream,delimiter='\t',lineterminator='\n')
            writer.writerow(headers)
            writer.writerows(rows)
    except (ValueError, FileNotFoundError, KeyError) as exc:
        cli.exit(2,f'ptmantra: {exc}\n')


if __name__=='__main__':
    main()
