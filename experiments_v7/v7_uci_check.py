import sys, numpy as np, pandas as pd
U, CSV = sys.argv[1], sys.argv[2]
cols = ["age","sex","cp","trestbps","chol","fbs","restecg","thalch","exang","oldpeak","slope","ca","thal","num"]
parts = []
for f, site in [("cleveland","Cleveland"),("hungarian","Hungary"),("switzerland","Switzerland"),("va","VA Long Beach")]:
    d = pd.read_csv(f"{U}/processed.{f}.data", header=None, names=cols, na_values="?"); d["site"] = site; parts.append(d)
o = pd.concat(parts, ignore_index=True)
print("공식 기관별", o.site.value_counts().to_dict(), len(o))
c = pd.read_csv(CSV).sort_values("id").reset_index(drop=True)
m = lambda s, d: s.map(d)
cc = pd.DataFrame({"age": c.age, "sex": m(c.sex, {"Male":1,"Female":0}),
    "cp": m(c.cp, {"typical angina":1,"atypical angina":2,"non-anginal":3,"asymptomatic":4}),
    "trestbps": c.trestbps, "chol": c.chol, "fbs": c.fbs.map({True:1,False:0,"True":1,"False":0}),
    "restecg": m(c.restecg, {"normal":0,"st-t abnormality":1,"lv hypertrophy":2}), "thalch": c.thalch,
    "exang": c.exang.map({True:1,False:0,"True":1,"False":0}), "oldpeak": c.oldpeak, "num": c.num})
bad = []
for k in cc.columns:
    a, b = o[k].astype(float).values, cc[k].astype(float).values
    diff = ~((a == b) | (np.isnan(a) & np.isnan(b)) | (np.abs(a - b) < 1e-9))
    bad.append((k, int(diff.sum())))
print("필드별 불일치 행 수", bad)
site_diff = np.flatnonzero(o.site.values != c.dataset.values)
print("기관 라벨 불일치:", [(int(c.id[i]), c.dataset[i], o.site[i]) for i in site_diff])
i = int(np.flatnonzero(c.id.values == 304)[0])
print("id=304 CSV:", c.iloc[i][["age","sex","cp","trestbps","chol","thalch","num","dataset"]].tolist())
print("공식 304번째 행:", o.iloc[i][["age","sex","cp","trestbps","chol","thalch","num","site"]].tolist())
print("공식 헝가리 첫 행:", o[o.site=="Hungary"].iloc[0][["age","sex","cp","trestbps","chol","thalch","num"]].tolist())
