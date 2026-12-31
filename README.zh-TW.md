# MoldSolve

開源、GPU 加速的三維射出成型模擬：**充填 → 保壓與冷卻 → 翹曲與殘留應力**，並可計算模具與冷卻水道的溫度。以 Python 和 JAX 撰寫，同一份程式可在 CPU 或 GPU 上執行。

[English](README.md)。其他文件目前只有英文：[方法](docs/method.md)、[設定檔](docs/case_file.md)、[和實驗比較](docs/validation.md)、[速度](docs/performance.md)。

![淺盤範例](docs/figures/tray.png)

## 現況：早期版本，供研究使用

**不能取代商用模流軟體。** 目前所知的準確度：

| | 結果 |
|---|---|
| 解析解與獨立計算 | 流動、充填、保壓、熱傳、鬆弛、彎曲，見 `tests/` |
| 模穴壓力（聚苯乙烯平板、ABS 長條） | 峰值 44～47 MPa，均方根誤差 1～2 MPa。有兩項（平板）與三項（長條）輸入沒有照論文印的使用 |
| 收縮（聚苯乙烯平板，11 組條件） | 誤差 0.11（沿流向）與 0.16（垂直）個百分點均方根，量測範圍 0.27～0.68%。隨保壓下降的趨勢正確，但幅度只有量測的五到六成 |
| 殘留應力 | 分布形狀正確，但偏大：壓應力峰值是量測的 1.4～1.5 倍（ABS）與 2.6 倍（聚苯乙烯），芯部的拉應力約 3 倍。獨立的一維模型得到同樣的結果。一部分可能來自量測時的應力鬆弛，尚未證明 |
| 實際零件的翹曲、雙折射 | 沒有和量測比過 |
| 商用軟體 | 準確度和速度都沒有比過 |

沒有參數是對著這些量測擬合的，但也不是盲測；看過數據之後才做的選擇列在[比較文件](docs/validation.md)。

沒有模擬：流道、嵌件、纖維、結晶、排氣、噴流。曲面和斜面會變成階梯狀。

## 安裝

Python 3.12 以上。翹曲與殘留應力需要 JAX-FEM（選用）。

```bash
git clone https://github.com/gclinian/moldsolve && cd moldsolve
python -m venv .venv && . .venv/bin/activate
pip install -e ".[warp]"          # CPU
pip install -e ".[warp,gpu]"      # NVIDIA GPU，Linux
```

## 執行範例

```bash
python examples/tray/make_stl.py                 # 產生 tray.stl
python -m moldsolve examples/tray/case.yaml      # 桌上型電腦的 CPU 約幾分鐘
```

結果在 `examples/tray/results/`：JSON 摘要，以及可用 ParaView 開啟的 `.vtu`。範例的格子很粗，只示範流程；要有意義的數字請用 `--cell 0.25`，建議在 GPU 上跑。`cooled.yaml` 是同一個零件，改用冷卻水道計算模壁溫度。

模擬自己的零件需要：含澆口的 STL、材料檔（參考 `data/materials/`）、[設定檔](docs/case_file.md)。

## 授權

GPL-3.0-or-later。用到的套件列在 [THIRD_PARTY.md](THIRD_PARTY.md)。本專案獨立開發，和 Moldex3D、Moldflow 及其公司無關。
