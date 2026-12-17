# Bilan Expérimental H3.1 — Équivalence TOST Float32 → INT8 (Campagne Préenregistrée)

**Protocole préenregistré :** `reports/protocole_h31_equivalence_20261210.md`  
**Script :** `src/h31_equivalence_experiment.py`  
**Résultats bruts :** `experiments/results/h31_equivalence_20261210/summary.json` (`180` plis, `3403,5 s`)  
**Statut H3.1 :** **`SUPPORTED`**

## 1. Synthèse des critères préenregistrés
| Critère | Seuil préenregistré | Valeur observée | Verdict |
| --- | --- | --- | --- |
| Réduction de taille INT8 vs Float32 | $\le 0{,}50$ ($\ge 50\,\%$) | `27 264 / 70 592` = `0,3862` (`-61,38 %`) | Validé |
| Équivalence `none` à `0°` | $p_{\text{TOST}} < 0{,}05$ & $\text{IC}_{95\,\%,\text{inf}} > -0{,}01$ | $p = 1{,}72 \times 10^{-14}$, $\text{IC}_{95\,\%} = [-0{,}00026,\, +0{,}00241]$ | Validé |
| Équivalence `rotation` à `0°` | $p_{\text{TOST}} < 0{,}05$ & $\text{IC}_{95\,\%,\text{inf}} > -0{,}01$ | $p = 3{,}15 \times 10^{-10}$, $\text{IC}_{95\,\%} = [-0{,}00404,\, -0{,}00055]$ | Validé |
| Équivalence `rotation` à `90°` | $p_{\text{TOST}} < 0{,}05$ & $\text{IC}_{95\,\%,\text{inf}} > -0{,}01$ | $p = 8{,}15 \times 10^{-10}$, $\text{IC}_{95\,\%} = [-0{,}00216,\, +0{,}00249]$ | Validé |

## 2. Résultats détaillés ($n = 30$ sujets LOSO, graines inédites `44, 55, 66`)
| Régime & Angle | Float32 F1 macro | INT8 F1 macro | $\Delta$ (INT8 − F32) | IC 95 % | $p_{\text{TOST}}$ ($\delta = 0{,}01$) | Accord INT8/F32 |
| --- | --- | --- | --- | --- | --- | --- |
| `none` · `0°` | `0,9041 ± 0,1117` | `0,9052 ± 0,1113` | `+0,00108` | `[-0,00026, +0,00241]` | `1,72e-14` | `99,63 %` |
| `none` · `90°` | `0,0930 ± 0,0426` | `0,0925 ± 0,0429` | `-0,00055` | `[-0,00248, +0,00138]` | `3,23e-11` | `99,45 %` |
| `rotation` · `0°` | `0,8246 ± 0,1072` | `0,8223 ± 0,1084` | `-0,00229` | `[-0,00404, -0,00055]` | `3,15e-10` | `99,36 %` |
| `rotation` · `90°` | `0,5592 ± 0,0877` | `0,5593 ± 0,0892` | `+0,00017` | `[-0,00216, +0,00249]` | `8,15e-10` | `98,67 %` |

## 3. H3.1 — Test d'équivalence TOST

![Figure 1 — Marge d'équivalence TOST entre Float32 et INT8](figures/h31_tost_equivalence.png)

*Figure 1 : Test d'équivalence TOST pour la différence de Macro F1 ($\Delta\text{F1} = \text{F1}_{\text{INT8}} - \text{F1}_{\text{Float32}}$) sur les 30 sujets LOSO (graines 44, 55, 66, régime `none` à 0°). Fichiers vectoriel et haute résolution : [h31_tost_equivalence.svg](figures/h31_tost_equivalence.svg) et [h31_tost_equivalence.png](figures/h31_tost_equivalence.png).*

**Interprétation scientifique.** La différence observée entre le modèle quantifié INT8 (`0,9052`) et la référence Float32 (`0,9041`) s'établit à $\Delta\text{F1} = +0{,}00108$, avec un intervalle de confiance à 95 % de $[-0{,}00026\,;\, +0{,}00241]$. Comme l'intégralité de cet intervalle de confiance — et non uniquement l'estimation ponctuelle — est strictement contenue à l'intérieur de la marge d'équivalence préenregistrée $[-\delta\,;\, +\delta] = [-0{,}01\,;\, +0{,}01]$ ($p_{\text{TOST}} = 1{,}72 \times 10^{-14} < 0{,}05$), les deux hypothèses nulles de non-équivalence sont rejetées. Cela démontre statistiquement que la compression INT8 (`−61,38 %` de taille) préserve une performance prédictive équivalente au modèle Float32.

## 4. Conclusion sur H3.1
Sur une réplication indépendante de `180` plis LOSO (`30` sujets × `3` graines inédites `44, 55, 66` × `2` régimes), la quantification INT8 TFLite réduit la taille du modèle de `61,38 %` (`70 592` $\to$ `27 264` octets) et satisfait le test formel d'équivalence TOST ($\delta = 0{,}01$) ainsi que la non-infériorité à 95 % aussi bien à `0°` qu'à `90°` sur l'ensemble des 30 sujets, avec un accord de prédiction supérieur à `98,6 %` dans toutes les conditions. L'hypothèse **H3.1** passe donc légitimement au statut **`SUPPORTED`**, tout en conservant intactes les archives historiques (`fair_loso_quantization_v1`, `fair_analysis_v1`).
