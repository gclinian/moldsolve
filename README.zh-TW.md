# MoldSolve

開源、GPU 加速的三維射出成型模擬：**充填 → 保壓與冷卻（含結晶）→ 翹曲與殘留應力**，並可計算模具與冷卻水道的溫度。輸入 STL，輸出可直接用瀏覽器開啟的結果頁。筆電或 NVIDIA GPU 都能跑。

[English](README.md)。其他文件目前只有英文：[方法](docs/method.md)、[設定檔](docs/case_file.md)、[和實驗比較](docs/validation.md)、[速度](docs/performance.md)、[變更紀錄](CHANGELOG.md)。

![淺盤範例](docs/figures/tray.png)

## 功能

- **充填**：流動前緣、壓力、剪切生熱、包風、縫合線、鎖模力。可設多個澆口，各有開啟時間；可依體積、時間或壓力切換保壓；可設機台壓力上限。
- **保壓與冷卻**：體積隨壓力變化、澆口凝固時間、凹痕與空孔、收縮。
- **結晶性塑膠**：結晶動力學（Schneider、Nakamura），包括結晶熱、體積變化與對黏度的影響。
- **模具**：含冷卻水道的穩定週期溫度，由流量計算水側熱傳係數。
- **翹曲與殘留應力**：黏彈性凝固；沒有鬆弛數據的材料用彈性模型。
- **結果**：一個 HTML 頁面，含三維零件、充填動畫、曲線與數值；另有 ParaView 檔與 JSON 摘要。

**速度**：30 萬格的完整週期，RTX 4090 需 22 秒，8 核心 CPU 需 2.8 分鐘（[詳細數字](docs/performance.md)）。

## 能取代商用軟體嗎？

還不能。目前涵蓋上列步驟，適用於沒有填充物的塑膠。已知的準確度：

| | 結果 |
|---|---|
| 解析解與獨立計算 | 流動、充填、保壓、熱傳、結晶、鬆弛、彎曲，見 `tests/` |
| 模穴壓力（聚苯乙烯平板、ABS 長條） | 峰值 43～47 MPa，均方根誤差 1～3 MPa。有兩項（平板）與三項（長條）輸入沒有照論文印的使用 |
| 模穴壓力（聚乙烯平板，含結晶） | 峰值 57 與 59 MPa，均方根誤差 4～5 MPa |
| 收縮（聚苯乙烯平板，11 組條件） | 誤差 0.12（沿流向）與 0.16（垂直）個百分點均方根，量測範圍 0.27～0.68%。隨保壓下降的趨勢正確，但幅度只有量測的五到六成 |
| 殘留應力 | 分布形狀正確，但偏大：壓應力峰值是量測的 1.4～1.5 倍（ABS）與 2.4 倍（聚苯乙烯），芯部的拉應力約 3 倍。獨立的一維模型得到同樣的結果。一部分可能來自量測時的應力鬆弛，尚未證明 |
| 實際零件的翹曲 | 沒有和量測比過 |
| 商用軟體 | 準確度和速度都沒有比過 |

沒有參數是對著這些量測擬合的，但也不是盲測；看過數據之後才做的選擇列在[比較文件](docs/validation.md)。

**還沒有**：纖維、嵌件與雙料、流道網路、排氣、彎曲的冷卻水道、噴流、雙折射。也沒有大型材料庫：目前三種塑膠的數據完整，其他材料要自備數據。曲面和斜面會變成階梯狀。

## 安裝

Python 3.12 以上，只在 Linux 上測試過。有 NVIDIA GPU（Turing 以後，驅動程式 580 以上）就會自動使用，不必另外安裝東西。

```bash
git clone https://github.com/gclinian/moldsolve && cd moldsolve
python -m venv .venv && . .venv/bin/activate
pip install -e .
```

## 執行範例

```bash
python examples/tray/make_stl.py                 # 產生 tray.stl
python -m moldsolve examples/tray/case.yaml      # 幾秒；第一次要編譯，約 20 秒
```

用瀏覽器開啟 `examples/tray/results/tray.html`。範例的格子很粗，只示範流程；`--cell 0.25` 讓壁厚有 8 格。`cooled.yaml` 是同一個零件改用冷卻水道，`hdpe.yaml` 改用聚乙烯。

模擬自己的零件需要：含澆口的 STL、材料檔（參考 `data/materials/`）、[設定檔](docs/case_file.md)。

## 授權

GPL-3.0-or-later。用到的套件列在 [THIRD_PARTY.md](THIRD_PARTY.md)。本專案獨立開發，和 Moldex3D、Moldflow 及其公司無關。
