import pandas as pd, numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import AllChem, rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
ds=pd.read_csv('/mnt/user-data/uploads/parp1_data.csv')[['molecule_id','pIC50','IC50','smiles']]
hits=pd.read_csv('/mnt/user-data/uploads/top_5_hits_with_smiles.csv')
approved={'Olaparib':'O=C(c1cc(Cc2n[nH]c(=O)c3ccccc23)ccc1F)N1CCN(C(=O)C2CC2)CC1',
'Niraparib':'NC(=O)c1cccc2cn(-c3ccc(C4CCCNC4)cc3)nc12',
'Rucaparib':'CNCc1ccc(cc1)-c1[nH]c2cc(F)cc3c2c1CCNC3=O',
'Talazoparib':'CN1C(=NC=N1)C2C(Nc3cc(F)cc4c3C2=NNC4=O)c5ccc(F)cc5',
'Veliparib':'CC1(CCCN1)c1nc2c(C(N)=O)cccc2[nH]1'}
gen=rdFingerprintGenerator.GetMorganGenerator(radius=2,fpSize=2048)
lf=rdMolStandardize.LargestFragmentChooser(); un=rdMolStandardize.Uncharger()
te=rdMolStandardize.TautomerEnumerator()
def std(smi):
    m=Chem.MolFromSmiles(smi)
    m=lf.choose(m); m=un.uncharge(m)
    Chem.RemoveStereochemistry(m)
    m=te.Canonicalize(m)
    return Chem.MolFromSmiles(Chem.MolToSmiles(m))
def raw(smi): return Chem.MolFromSmiles(smi)
def scaf(m):
    s=MurckoScaffold.GetScaffoldForMol(m); return s
def run(prep,label):
    dm=[prep(s) for s in ds.smiles]
    dscaf=[Chem.MolToSmiles(scaf(m)) for m in dm]
    dfp=[gen.GetFingerprint(m) for m in dm]
    out=[];sc=[]
    ap={k:prep(v) for k,v in approved.items()}
    apf={k:gen.GetFingerprint(scaf(m)) for k,m in ap.items()}
    for _,r in hits.iterrows():
        m=prep(r.smiles); s=scaf(m); ssmi=Chem.MolToSmiles(s)
        sf=gen.GetFingerprint(s)
        sims={k:DataStructs.TanimotoSimilarity(sf,v) for k,v in apf.items()}
        best=max(sims,key=sims.get)
        fp=gen.GetFingerprint(m)
        w=np.array(DataStructs.BulkTanimotoSimilarity(fp,dfp))
        i=int(w.argmax())
        out.append(dict(Compound=r.Compound,scaffold=ssmi,**{k:round(v,2) for k,v in sims.items()},MostSimilar=best,
            MaxSim=round(w[i],3),NN_ID=ds.molecule_id[i],NN_pIC50=round(ds.pIC50[i],2),NN_SMILES=ds.smiles[i],
            n_ge050=int((w>=0.5).sum()),n_same_scaffold=int(sum(1 for x in dscaf if x==ssmi)),
            std_smiles=Chem.MolToSmiles(m)))
    # phthalazinone core count
    core=Chem.MolFromSmarts('O=c1[nH]ncc2ccccc12') 
    core2=Chem.MolFromSmarts('[#8]~[#6]1~[#7]~[#7]~[#6]~[#6]2~[#6]~[#6]~[#6]~[#6]~[#6]~1~2')
    nph=sum(1 for m in dm if m.HasSubstructMatch(core2))
    df=pd.DataFrame(out); df.attrs['nph']=nph; df.to_csv(f'{label}.csv',index=False)
    return df,nph
for lab,p in [('before',raw),('after',std)]:
    df,n=run(p,lab); print('=====',lab,'phthalazinone-like core n=',n)
    print(df.drop(columns=['NN_SMILES','std_smiles']).to_string())
