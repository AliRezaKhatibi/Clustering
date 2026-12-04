"""Generate CSV atlas, evidence, project data, notebooks and static gallery."""
from pathlib import Path
import contextlib
import io
import json
import os
import sys
import warnings
import html

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from scipy.spatial.distance import cdist
from clusterlab.datasets import FAMILIES, make_dataset, save_atlas
from clusterlab.algorithms import METHODS, cluster, numpy_kmeans
from clusterlab.evaluation import run
from clusterlab.projects import CASES, scenario

OUT = ROOT / "results"
ASSETS = ROOT / "assets"
PALETTE = ["#44c4c0", "#ffae6c", "#94a9ff", "#ef85ae", "#d9d36d", "#bc8df5", "#9ae4a0", "#f7e4c3", "#7dc5f2"]


def svg_plot(x, labels, title, subtitle=""):
    x = PCA(n_components=2).fit_transform(x) if x.shape[1] > 2 else x
    low, high = x.min(0), x.max(0)
    xy = (x-low)/np.maximum(high-low, 1e-8)
    dots = "".join(f'<circle cx="{45+xy[i,0]*470:.1f}" cy="{320-xy[i,1]*240:.1f}" r="3.1" fill="{PALETTE[int(y)%len(PALETTE)] if y>=0 else "#8491a8"}" opacity=".85"/>' for i,y in enumerate(labels))
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="560" height="370" viewBox="0 0 560 370"><rect width="560" height="370" rx="18" fill="#111c36"/><text x="28" y="34" fill="#f3f6ff" font-family="sans-serif" font-size="21" font-weight="bold">{html.escape(title)}</text><text x="28" y="55" fill="#a5b5d1" font-family="sans-serif" font-size="12">{html.escape(subtitle)}</text><path d="M35 72V330H530" stroke="#64748b" fill="none"/>{dots}<text x="35" y="352" fill="#a5b5d1" font-family="sans-serif" font-size="11">XVARNA  /  reference or predicted groups; gray = unassigned</text></svg>\n'


def save_svg(path, x, labels, title, subtitle=""):
    path.write_text(svg_plot(x, labels, title, subtitle), encoding="utf-8")


def animate_lloyd():
    """Animate actual centroid positions and assignment changes using SVG SMIL."""
    x,_ = make_dataset("overlap", seed=44)
    _, history = numpy_kmeans(x,3,seed=1,trace=True)
    history = np.array(history)
    lo, hi = x.min(0), x.max(0)
    def coords(points):
        return (points-lo)/np.maximum(hi-lo,1e-8)*[470,-240]+[45,320]
    xy = coords(x)
    centers = coords(history)
    partitions = [cdist(x,c).argmin(axis=1) for c in history]
    duration = f"{len(history)*.7:.1f}s"
    pieces=[]
    for i,(cx,cy) in enumerate(xy):
        colors = ";".join(PALETTE[p[i]] for p in partitions)
        pieces.append(f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="3.3" fill="{PALETTE[partitions[0][i]]}"><animate attributeName="fill" values="{colors}" calcMode="discrete" dur="{duration}" repeatCount="indefinite"/></circle>')
    for i in range(3):
        xs = ";".join(f"{c[i,0]:.2f}" for c in centers)
        ys = ";".join(f"{c[i,1]:.2f}" for c in centers)
        pieces.append(f'<circle cx="{centers[0,i,0]:.2f}" cy="{centers[0,i,1]:.2f}" r="10" stroke="white" stroke-width="2" fill="{PALETTE[i]}"><animate attributeName="cx" values="{xs}" calcMode="discrete" dur="{duration}" repeatCount="indefinite"/><animate attributeName="cy" values="{ys}" calcMode="discrete" dur="{duration}" repeatCount="indefinite"/></circle>')
    (ASSETS/"lloyd.svg").write_text('<svg xmlns="http://www.w3.org/2000/svg" width="560" height="370" viewBox="0 0 560 370"><rect width="560" height="370" rx="18" fill="#111c36"/><text x="28" y="34" fill="white" font-size="21" font-family="sans-serif">Lloyd iterations / Actual computed trace</text><text x="28" y="55" fill="#a5b5d1" font-size="12" font-family="sans-serif">Large circles: centroids; color: current assignment</text>'+"".join(pieces)+'</svg>\n',encoding="utf-8")


def notebook(path, title, overview, code, takeaway):
    intro = """from pathlib import Path
import sys
root = Path.cwd()
if not (root / 'clusterlab').exists():
    root = root.parent
sys.path.insert(0, str(root))
import numpy as np
import pandas as pd
from clusterlab.datasets import make_dataset
from clusterlab.algorithms import cluster, METHODS, numpy_kmeans
from clusterlab.evaluation import run, evaluate, stability
from clusterlab.projects import scenario
"""
    namespace = {}
    cells = [{"cell_type":"markdown","metadata":{},"source":[f"# {title}\n\n{overview}\n"]}]
    for i, source in enumerate([intro, code], 1):
        stream = io.StringIO()
        with contextlib.redirect_stdout(stream):
            exec(compile(source, str(path), "exec"), namespace)
        output = stream.getvalue()
        cells.append({"cell_type":"code","metadata":{},"execution_count":i,"source":source.splitlines(keepends=True),
                      "outputs":[{"output_type":"stream","name":"stdout","text":output.splitlines(keepends=True)}] if output else []})
    cells.append({"cell_type":"markdown","metadata":{},"source":[takeaway]})
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i}"
    path.write_text(json.dumps({"cells":cells,"metadata":{"kernelspec":{"display_name":"Python 3","language":"python","name":"python3"},"language_info":{"name":"python","version":f"{sys.version_info.major}.{sys.version_info.minor}"}},"nbformat":4,"nbformat_minor":5}, ensure_ascii=False, indent=1)+"\n", encoding="utf-8")


LESSONS = [
    ("01_geometry", "Geometry and labels", "Inspect generated groups and why labels never enter fitting.", "x, y = make_dataset('blobs')\nprint(x.shape, np.unique(y, return_counts=True))\nprint(evaluate(x, cluster(x, 'kmeans'), y))", "Reference labels are evaluation metadata, not features."),
    ("02_lloyd", "Lloyd's algorithm", "Derive assignment and centroid updates with NumPy.", "x, y = make_dataset('blobs')\nz, history = numpy_kmeans(x, 3, trace=True)\nfor centers in history:\n    print(np.round(((x[:, None]-centers[None])**2).sum(2).min(1).sum(), 3))", "Objective decreases until convergence; local minima are possible."),
    ("03_scaling", "Feature scaling", "Compare raw and standardized geometry.", "x,y=make_dataset('mixed_scale')\nfor scale in (False,True):\n    print(scale, run(x,y,'kmeans',scale=scale)[1])", "Scaling is a modeling choice, not a universal improvement."),
    ("04_choose_k", "Choosing k", "Compare internal metrics over candidate cluster counts.", "x,y=make_dataset('overlap')\nfor k in range(2,8):\n    print(k, evaluate(x,cluster(x,'kmeans',k),y))", "Internal scores may disagree with reference groups."),
    ("05_hierarchy", "Hierarchical linkage", "Compare four linkage rules; examine chaining.", "x,y=make_dataset('bridges')\nfor m in ('ward','single','average','complete'):\n    print(m, evaluate(x,cluster(x,m,k=2),y))", "Single linkage may chain via bridges."),
    ("06_density", "Density and noise", "Compare three density methods.", "x,y=make_dataset('outliers')\nfor m in ('dbscan','hdbscan','optics'):\n    print(m, evaluate(x,cluster(x,m,k=2),y))", "Coverage is essential when algorithms reject noise."),
    ("07_nonconvex", "Non-convex geometry", "Contrast partitions of circles and moons.", "for f in ('moons','rings','spirals'):\n    x,y=make_dataset(f)\n    for m in ('kmeans','spectral_neighbors','dbscan'):\n        print(f,m,evaluate(x,cluster(x,m,2),y))", "Geometry and graph connectivity can dominate performance."),
    ("08_mixture", "Probabilistic mixtures", "Inspect soft posterior probabilities.", "from sklearn.mixture import GaussianMixture\nx,y=make_dataset('overlap')\nmodel=GaussianMixture(n_components=3,random_state=42).fit(x)\nprint(np.round(model.predict_proba(x[:5]),3))\nprint('BIC',model.bic(x))", "A mixture component is not automatically a semantic cluster."),
    ("09_highdim", "High-dimensional data", "Compare full features and PCA projection.", "from sklearn.decomposition import PCA\nfrom sklearn.preprocessing import StandardScaler\nx,y=make_dataset('high_dim')\nz=PCA(n_components=2).fit_transform(StandardScaler().fit_transform(x))\nprint(evaluate(x,cluster(x,'kmeans'),y))\nprint(evaluate(z,cluster(z,'kmeans'),y))", "A 2D chart is not evidence that the full feature space separates."),
    ("10_stability", "Stability across seeds", "Compare partitions of identical samples.", "x,y=make_dataset('overlap')\nfor m in ('kmeans','numpy_kmeans','gmm_full'):\n    a=stability(x,m)\n    print(m,round(np.mean(a),3),np.round(a,3))", "Seed stability alone does not measure validity."),
    ("11_null", "Null hypothesis and clustering", "Run methods where no reference clusters exist.", "x,y=make_dataset('uniform_null')\nfor m in ('kmeans','dbscan','ward'):\n    print(m,evaluate(x,cluster(x,m),y))", "Algorithms can partition random data; ARI is undefined for this null."),
    ("12_benchmark", "Reading the benchmark", "Inspect repeated-seed results without selecting a universal champion.", "df=pd.read_csv(root/'results'/'benchmark.csv')\nprint(df.groupby('method').agg(mean_ari=('ari','mean'),mean_coverage=('coverage','mean')).round(3).to_string())", "Scores reflect fixed configurations on synthetic data, not a universal leaderboard."),
    ("13_iris", "Real dataset: Iris", "Cluster Iris measurements; use botanical labels only afterward.", "from sklearn.datasets import load_iris\nx,y=load_iris(return_X_y=True)\nfor m in ('kmeans','ward','gmm_full'):\n    print(m,evaluate(x,cluster(x,m),y))", "Species labels and unsupervised partitions need not coincide."),
    ("14_mall", "Real dataset: Mall customers", "Analyze spend and annual income without true labels.", "df=pd.read_csv(root/'data'/'Mall_Customers.csv')\nprint(df.columns.tolist())\nx=df.iloc[:,-2:].to_numpy(dtype=float)\nfor k in (2,3,4,5,6):\n    print(k,evaluate(x,cluster(x,'kmeans',k)))", "These exploratory clusters are not validated customer personas."),
]


def main():
    os.chdir(ROOT)
    for path in [OUT, ASSETS, ROOT/"notebooks", ROOT/"projects", ROOT/"data"/"projects", ROOT/"docs"]:
        path.mkdir(parents=True, exist_ok=True)
    save_atlas(ROOT/"data"/"synthetic")
    rows = []
    for family in FAMILIES:
        for seed in (42,43):
            x,y = make_dataset(family,seed)
            k = max(2, len(set(y)-{-1})) if family != "uniform_null" else 3
            if seed==42:
                save_svg(ASSETS/f"{family}.svg",x,y,family.replace("_"," ").title(),"Synthetic reference / seed 42")
            for method in METHODS:
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    labels, metrics = run(x,y,method,k,seed)
                rows.append({"family":family,"seed":seed,"method":method,"k_requested":k,**metrics,"warnings":len(captured)})
                if seed == 42 and family in {"moons","rings","outliers","blobs"} and method in {"kmeans","dbscan","spectral_neighbors","hdbscan"}:
                    save_svg(ASSETS/f"{family}_{method}.svg",x,labels,f"{family.title()} / {method}","Predicted labels / fixed configuration")
    df = pd.DataFrame(rows)
    df.to_csv(OUT/"benchmark.csv",index=False,float_format="%.6f")
    df.groupby("method")[["ari","nmi","coverage","silhouette"]].agg(["mean","std","count"]).to_csv(OUT/"summary.csv",float_format="%.6f")
    animate_lloyd()
    lesson_figures = {
        "01_geometry":"blobs", "02_lloyd":"lloyd", "03_scaling":"mixed_scale",
        "04_choose_k":"overlap", "05_hierarchy":"bridges", "06_density":"outliers_dbscan",
        "07_nonconvex":"rings_spectral_neighbors", "08_mixture":"overlap",
        "09_highdim":"high_dim", "10_stability":"overlap", "11_null":"uniform_null",
        "12_benchmark":"moons_kmeans",
    }
    for stem,title,overview,code,takeaway in LESSONS:
        if stem in lesson_figures:
            takeaway += f"\n\n![Related visualization](../assets/{lesson_figures[stem]}.svg)"
        notebook(ROOT/"notebooks"/f"{stem}.ipynb",title,overview,code,takeaway)
    for name in CASES:
        x,y,names,question = scenario(name)
        pd.DataFrame(np.c_[x,y],columns=names+["reference_label"]).to_csv(ROOT/"data"/"projects"/f"{name}.csv",index=False,float_format="%.6f")
        for method in ("kmeans","dbscan"):
            save_svg(ASSETS/f"project_{name}_{method}.svg",x,cluster(x,method,3),f"{name.replace('_',' ').title()} / {method}","Synthetic simulation; exploratory only")
        notebook(ROOT/"projects"/f"{name}.ipynb", name.replace("_"," ").title(), f"**Synthetic case study.** {question}",
                 f"x,y,features,question=scenario({name!r})\nprint(question, features)\nprint(pd.DataFrame(x,columns=features).describe().round(2).to_string())\nfor method in ('kmeans','dbscan','ward','spectral_neighbors'):\n    print(method,evaluate(x,cluster(x,method,3),y))\nfor k in (2,3,4,5):\n    print('k',k,'internal',evaluate(x,cluster(x,'kmeans',k))['silhouette'])",
                 f"Compare internal metrics, reference scores and coverage.\n\n![K-means output](../assets/project_{name}_kmeans.svg)\n\n![DBSCAN output](../assets/project_{name}_dbscan.svg)\n\n**Extension:** change the simulation seed, examine sensitivity and explain your decision. This is not a validated operational recommendation.")
    notebook(ROOT/"projects"/"image_palette.ipynb", "Image palette compression",
             "Create an actual RGB image, quantize pixels with K-means, and compare reconstruction error.",
             """from sklearn.cluster import KMeans
yy,xx=np.mgrid[0:64,0:64]
image=np.stack([xx/63,yy/63,(np.sin(xx/9)+1)/2],axis=-1)
pixels=image.reshape(-1,3)
for k in (4,8,16):
    model=KMeans(n_clusters=k,n_init=5,random_state=42).fit(pixels)
    restored=model.cluster_centers_[model.labels_].reshape(image.shape)
    print(k,'RGB MSE',round(float(np.mean((image-restored)**2)),6),'palette',np.round(model.cluster_centers_[:3],2).tolist())
""", "The palette trades reconstruction error for fewer colors. Compare actual file sizes separately; palette count alone does not determine PNG compression.")
    notebook(ROOT/"projects"/"text_topics.ipynb", "Topic discovery from text",
             "Cluster a small invented document corpus by TF-IDF features. No external service or personal data.",
             """from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
docs=['python array matrix code','numpy matrix array python','python code tensor numpy','matrix tensor array code',
      'soil crop water farm','farm plant soil crop','crop irrigation water plant','soil plant irrigation farm',
      'music piano rhythm song','rhythm guitar piano music','guitar song music melody','piano melody rhythm song']
vectorizer=TfidfVectorizer()
x=vectorizer.fit_transform(docs)
model=KMeans(n_clusters=3,n_init=10,random_state=42).fit(x)
terms=vectorizer.get_feature_names_out()
for i,center in enumerate(model.cluster_centers_):
    words=terms[np.argsort(center)[-4:][::-1]]
    print('cluster',i,'keywords',words.tolist(),'documents',[docs[j] for j in np.flatnonzero(model.labels_==i)])
""", "Keywords are descriptive, not topic ground truth. Try unrelated documents and different vocabulary.")
    notebook(ROOT/"projects"/"temporal_patterns.ipynb", "Time-series load pattern clustering",
             "Simulate 90 daily profiles and extract time-domain characteristics rather than treating timestamps as features.",
             """rng=np.random.default_rng(42)
t=np.arange(24)
ref=np.repeat(np.arange(3),30)
profiles=np.array([20+9*np.cos((t-peak)*np.pi/12)+rng.normal(0,1.2,24) for peak in [5,13,20] for _ in range(30)])
features=np.c_[profiles.mean(1),profiles.std(1),profiles[:,0:8].mean(1),profiles[:,8:16].mean(1),profiles[:,16:24].mean(1)]
for method in ('kmeans','ward','gmm_full'):
    print(method,evaluate(features,cluster(features,method),ref))
""", "A meaningful distance between profiles depends on whether phase, amplitude and baseline are relevant to the task.")
    gallery = "\n".join(f'<figure data-kind="reference"><img loading="lazy" src="../assets/{f}.svg" alt="{f}"><figcaption>{html.escape(d)}</figcaption></figure>' for f,d in FAMILIES.items())
    gallery += "\n".join(f'<figure data-kind="comparison"><img loading="lazy" src="../assets/{f}_{m}.svg" alt="{f} {m}"><figcaption>{f} / {m}</figcaption></figure>' for f in ("moons","rings","outliers","blobs") for m in ("kmeans","dbscan","spectral_neighbors","hdbscan"))
    gallery += "\n".join(f'<figure data-kind="project"><img loading="lazy" src="../assets/project_{p}_{m}.svg" alt="{p} {m}"><figcaption>{p} / {m}</figcaption></figure>' for p in CASES for m in ("kmeans","dbscan"))
    (ROOT/"docs"/"gallery.html").write_text("""<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>XVARNA Clustering Lab</title><style>body{background:#0b1325;color:#eef3ff;font:16px system-ui;margin:0;padding:24px}header{max-width:1100px;margin:auto}h1{font-size:clamp(28px,5vw,52px)}button{background:#223456;color:white;border:1px solid #61779f;border-radius:22px;padding:12px;margin:4px;cursor:pointer}button:focus{outline:2px solid #44c4c0}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr));gap:18px;max-width:1400px;margin:24px auto}figure{margin:0;background:#152039;border-radius:18px;overflow:hidden}img{width:100%;display:block}figcaption{padding:14px;color:#acc3e9}a{color:#44c4c0}</style><header><p>XVARNA • RESEARCH COLLECTION / 01</p><h1>Clustering Atlas</h1><p>Explore 15 geometries and predicted partitions. Gray denotes unassigned points. Project scenarios are synthetic.</p><button data-filter="all">All</button><button data-filter="reference">Geometries</button><button data-filter="comparison">Algorithms</button><button data-filter="project">Projects</button><p><a href="../results/benchmark.csv">Download benchmark CSV</a></p></header><main>"""+gallery+"""</main><script>document.querySelectorAll('button').forEach(b=>b.onclick=()=>{document.querySelectorAll('figure').forEach(f=>f.hidden=b.dataset.filter!=='all'&&f.dataset.kind!==b.dataset.filter)})</script></html>""",encoding="utf-8")
    print(f"Generated {len(FAMILIES)*8} synthetic CSVs, {len(CASES)+3} projects, {len(LESSONS)} lessons, {len(rows)} benchmark runs.")


if __name__ == "__main__":
    main()
