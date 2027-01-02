# MoldSolve

開源、GPU 加速的三維射出成型模擬：**充填 → 保壓與冷卻（含結晶）→ 翹曲與殘留應力**，並可計算模具與冷卻水道的溫度。輸入 STL 或 STEP，輸出可直接用瀏覽器開啟的結果頁。筆電或 NVIDIA GPU 都能跑。

### [**在瀏覽器裡看它運作 → gclinian.github.io/moldsolve**](https://gclinian.github.io/moldsolve/?lang=zh)

[![風扇葉輪的充填、保壓與冷卻，接著是模具溫度與翹曲後的零件](site/media/fan.webp)](https://gclinian.github.io/moldsolve/?lang=zh)

*這是 MoldSolve 的實際計算結果，由計算結果預先繪製：虛構的 ABS 風扇葉輪，直徑 120 mm，三個針點澆口、黃銅軸襯與隨形冷卻水道，共 <!--cells-->1,017,662<!----> 格。[`examples/fan`](examples/fan/case.yaml) 可以重新計算。*

[English](README.md)。其他文件目前只有英文：[方法](docs/method.md)、[設定檔](docs/case_file.md)、[和實驗比較](docs/validation.md)、[速度](docs/performance.md)、[變更紀錄](CHANGELOG.md)。

![葉輪的縫合線、凹痕、模具溫度與翹曲](site/media/fields.webp)

## 功能

- **充填**：流動前緣、壓力、剪切生熱、包風、縫合線、鎖模力。可設多個澆口，各有開啟時間；可依體積、時間或壓力切換保壓；可設機台壓力上限。
- **流道**：豎澆道、冷流道、熱流道與澆口，以快速的一維網路和三維模穴耦合計算：從噴嘴開始的壓力、廢料量，以及每個澆口的流量、溫度與凝固時間。可以一模多穴，各穴相同或不同。
- **保壓與冷卻**：體積隨壓力變化、澆口凝固時間、凹痕與空孔、收縮。
- **結晶性塑膠**：結晶動力學（Schneider、Nakamura），包括結晶熱、體積變化與對黏度的影響。
- **短纖維**：計算充填時的纖維取向，並據此計算各方向的剛性、收縮與翹曲。
- **金屬嵌件**：週期中的溫度、繞過嵌件的流動，以及嵌件不隨塑膠收縮而造成的應力與翹曲。
- **模具**：含冷卻水道（直線、彎曲或任意形狀的隨形水道）的穩定週期溫度，由流量計算水側熱傳係數。
- **翹曲與殘留應力**：黏彈性凝固；沒有鬆弛數據的材料用彈性模型。
- **結果**：一個 HTML 頁面，含三維零件、充填動畫、曲線與數值；另有 ParaView 檔與 JSON 摘要。
- **參數研究與最佳化**：同時計算多種設定，列出哪個設定影響什麼，並以少量計算找出在限制條件下最好的設定。
- **給腳本與 AI agent 使用**：每個指令都能以 JSON 回答，計算前先檢查輸入，也能直接查詢結果；另有 [MCP 伺服器](#給-ai-agent-使用)。

**速度**：30 萬格的完整週期，RTX 4090 需 22 秒，8 核心 CPU 需 2.8 分鐘（[詳細數字](docs/performance.md)）。

## 能取代商用軟體嗎？

還不能。目前涵蓋上列步驟，適用於一般塑膠，也可以含短纖維。已知的準確度：

| | 結果 |
|---|---|
| 解析解與獨立計算 | 流動、充填、保壓、熱傳、結晶、鬆弛、彎曲，見 `tests/` |
| 模穴壓力（聚苯乙烯平板、ABS 長條） | 峰值 43～47 MPa，均方根誤差 1～3 MPa。有兩項（平板）與三項（長條）輸入沒有照論文印的使用 |
| 模穴壓力（聚乙烯平板，含結晶） | 峰值 57 與 59 MPa，均方根誤差 4～5 MPa |
| 模穴壓力（聚碳酸酯平板） | 峰值超過 40 MPa，均方根誤差 6 MPa：壓力早半秒下降 |
| 收縮（聚苯乙烯平板，11 組條件） | 均方根誤差 0.07 個百分點；量測範圍 0.27～0.68%，量測本身的誤差最多 0.05。隨保壓下降的幅度和量測一致 |
| 玻璃纖維取向（圓盤） | 沿流向的均方根誤差 0.09～0.15，兩片量測圓盤彼此相差 0.05～0.11；參數來自流變儀 |
| 殘留應力（三片平板） | 最大壓應力是量測的 0.9 倍（ABS）、1.1 倍（聚碳酸酯）與 1.6 倍（聚苯乙烯）；壁厚中央的拉應力是 2.1～2.5 倍。各論文自己的計算分別是 1.6～3.8 倍與 2.1～3.2 倍 |
| 殘留應力（浸入水中的聚碳酸酯圓片） | 誤差和兩種量測方法之間的差異一樣大 |
| 實際零件的翹曲、含纖維的收縮、嵌件 | 沒有和量測比過 |
| 商用軟體 | 準確度和速度都沒有比過 |

沒有參數是對著這些量測擬合的，但也不是盲測；看過數據之後才做的選擇列在[比較文件](docs/validation.md)。

**還沒有**：雙料、多模穴因流道剪切生熱造成的充填不均、排氣、噴流、雙折射。也沒有大型材料庫：目前四種塑膠的數據完整，其他材料要自備數據。曲面和斜面會變成階梯狀。

## 安裝

Python 3.12 以上，只在 Linux 上測試過。有 NVIDIA GPU（Turing 以後，驅動程式 580 以上）就會自動使用，不必另外安裝東西。

```bash
git clone https://github.com/gclinian/moldsolve && cd moldsolve
python -m venv .venv && . .venv/bin/activate
pip install -e .               # 要讀 STEP 檔：pip install -e ".[step]"
```

## 執行範例

```bash
python examples/tray/make_stl.py                 # 產生 tray.stl
moldsolve run examples/tray/case.yaml            # 幾秒；第一次要編譯，約 20 秒
```

用瀏覽器開啟 `examples/tray/results/tray.html`。範例的格子很粗，只示範流程；`--cell 0.25` 讓壁厚有 8 格。`runners.yaml` 是一模兩穴，含豎澆道與流道；`cooled.yaml` 是同一個零件改用冷卻水道，`hdpe.yaml` 改用聚乙烯。

模擬自己的零件，需要含澆口的 STL 或 STEP 檔：

```bash
moldsolve inspect part.stl             # 尺寸、壁厚、對稱面、可能的澆口位置、建議的格子大小
moldsolve new part.stl                 # 產生 part.yaml，要自己決定的項目是 null
moldsolve check part.yaml              # 列出所有問題；沒有問題就說明會算什麼、大約多久
moldsolve run part.yaml
moldsolve query results/part.json warpage_um --top 5
moldsolve picture results/part.json warpage_um
moldsolve run part.yaml --set melt_C=230
moldsolve compare results/part.json results/part_melt230.json
moldsolve study part.yaml --vary melt_C=[220,240] --vary wall_C=[35,55] --best warpage_max_um
```

`moldsolve guide` 用一頁說明步驟，[設定檔](docs/case_file.md)說明每一個項目。

## 材料

程式內附材料檔，設定檔寫 `material: ps_678e` 就能用；`moldsolve materials` 會列出每一種是否完整、缺什麼。數據完整的有聚苯乙烯 `ps_678e`、聚乙烯 `hdpe_m80064`（含結晶）、ABS `abs_novodur_p2x`（p-v-T 來自姊妹牌號）。`pmma` 可以計算，但數值來自兩個牌號，部分是二手資料。

## 給 AI agent 使用

能執行指令的 agent 只需要這個 repo：[`AGENTS.md`](AGENTS.md) 和 `moldsolve guide` 說明步驟，以及哪些輸入必須詢問使用者、不可自行編造。Claude Code 會自動找到 `.claude/skills/` 裡的 skill。其他客戶端可以透過 MCP 使用同一組指令：

```bash
pip install -e ".[mcp]"
claude mcp add moldsolve -- "$PWD/.venv/bin/moldsolve" mcp
```

計算在背景執行，客戶端不必一直等待。伺服器以你的權限讀寫檔案，只適合在自己的電腦上使用。

## 授權

GPL-3.0-or-later。用到的套件列在 [THIRD_PARTY.md](THIRD_PARTY.md)。本專案獨立開發，和 Moldex3D、Moldflow 及其公司無關。
