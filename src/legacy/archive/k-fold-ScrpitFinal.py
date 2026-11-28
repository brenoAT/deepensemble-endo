import pandas as pd
import glob

arquivos = glob.glob("Resultados_*_fold*.xlsx")

dfs = [pd.read_excel(f) for f in arquivos]
df_all = pd.concat(dfs, ignore_index=True)

media = df_all.groupby("modelo").mean(numeric_only=True).reset_index()
media["fold"] = "mean"

df_final = pd.concat([df_all, media], ignore_index=True)
df_final.to_excel("Resultados_EfficientNetB2KFold_FINAL-.xlsx", index=False)

print(df_final)
