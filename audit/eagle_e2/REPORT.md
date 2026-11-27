# Gate E2 — internal patient generalization

DOES NOT ADVANCE under the predeclared held-out criterion. No validation scoring or longer training.

Fit12: 1, 10, 14, 16, 19, 21, 22, 24, 25, 26, 28, 29 (1320 slices). Held-out4: 2, 18, 23, 27 (549 slices). Original validation 5,6,8,30 excluded. All values below are percentages at nearest224; patient pooled pixels then equal-patient mean ± sample SD. Labels: fit12 for threshold selection/scoring, heldout4 for scoring only.

Historical development limitation: D2 teacher threshold .30 and F1 settings used these same sixteen patients earlier. New heads, prototypes, neighbours, K8 fits, naming and threshold selection exclude the four internal holdouts. This is not an untouched external evaluation.

## Main results

|Readout|Model|Seed|Batch|Operating point|Threshold|Fit IoU ± SD|Held-out IoU ± SD|Fit Dice ± SD|Held-out Dice ± SD|IoU gap|
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---:|
|prototype|E0|0|0|selected|0.2|86.3756 ± 1.6128|86.6049 ± 2.3189|92.6825 ± 0.9242|92.8094 ± 1.3174|-0.2294|
|prototype|E0|0|0|fixed_0.30|0.3|81.5840 ± 2.4566|82.9496 ± 2.8221|89.8396 ± 1.4939|90.6607 ± 1.6906|-1.3656|
|N2|E0|0|0|selected|0.3|85.5773 ± 1.8268|85.6145 ± 1.8083|92.2187 ± 1.0560|92.2422 ± 1.0402|-0.0372|
|N2|E0|0|0|fixed_0.30|0.3|85.5773 ± 1.8268|85.6145 ± 1.8083|92.2187 ± 1.0560|92.2422 ± 1.0402|-0.0372|
|N3|E0|0|0|selected|0.3|85.5773 ± 1.8268|85.6145 ± 1.8083|92.2187 ± 1.0560|92.2422 ± 1.0402|-0.0372|
|N3|E0|0|0|fixed_0.30|0.3|85.5773 ± 1.8268|85.6145 ± 1.8083|92.2187 ± 1.0560|92.2422 ± 1.0402|-0.0372|
|prototype|E0|1|0|selected|0.2|86.3756 ± 1.6128|86.6049 ± 2.3189|92.6825 ± 0.9242|92.8094 ± 1.3174|-0.2294|
|prototype|E0|1|0|fixed_0.30|0.3|81.5840 ± 2.4566|82.9496 ± 2.8221|89.8396 ± 1.4939|90.6607 ± 1.6906|-1.3656|
|N2|E0|1|0|selected|0.3|85.6270 ± 1.9100|85.7146 ± 1.9537|92.2466 ± 1.1031|92.2990 ± 1.1231|-0.0877|
|N2|E0|1|0|fixed_0.30|0.3|85.6270 ± 1.9100|85.7146 ± 1.9537|92.2466 ± 1.1031|92.2990 ± 1.1231|-0.0877|
|N3|E0|1|0|selected|0.3|85.6270 ± 1.9100|85.7146 ± 1.9537|92.2466 ± 1.1031|92.2990 ± 1.1231|-0.0877|
|N3|E0|1|0|fixed_0.30|0.3|85.6270 ± 1.9100|85.7146 ± 1.9537|92.2466 ± 1.1031|92.2990 ± 1.1231|-0.0877|
|prototype|E1b|0|0|selected|0.4|72.2659 ± 2.9284|74.4239 ± 3.2315|83.8694 ± 1.9873|85.3070 ± 2.1422|-2.1580|
|prototype|E1b|0|0|fixed_0.30|0.3|81.5840 ± 2.4566|82.9496 ± 2.8221|89.8396 ± 1.4939|90.6607 ± 1.6906|-1.3656|
|N2|E1b|0|0|selected|0.25|85.0958 ± 1.6690|84.9634 ± 1.7951|91.9398 ± 0.9749|91.8629 ± 1.0446|0.1323|
|N2|E1b|0|0|fixed_0.30|0.3|85.5773 ± 1.8268|85.6145 ± 1.8083|92.2187 ± 1.0560|92.2422 ± 1.0402|-0.0372|
|N3|E1b|0|0|selected|0.25|85.0958 ± 1.6690|84.9634 ± 1.7951|91.9398 ± 0.9749|91.8629 ± 1.0446|0.1323|
|N3|E1b|0|0|fixed_0.30|0.3|85.5773 ± 1.8268|85.6145 ± 1.8083|92.2187 ± 1.0560|92.2422 ± 1.0402|-0.0372|
|prototype|E1b|0|300|selected|0.4|85.1463 ± 2.1517|85.5543 ± 1.6709|91.9640 ± 1.2533|92.2083 ± 0.9622|-0.4080|
|prototype|E1b|0|300|fixed_0.30|0.3|84.7332 ± 2.1858|84.8354 ± 1.5169|91.7218 ± 1.2857|91.7902 ± 0.8867|-0.1023|
|N2|E1b|0|300|selected|0.25|85.6035 ± 2.0786|85.9800 ± 1.2671|92.2311 ± 1.1981|92.4579 ± 0.7285|-0.3766|
|N2|E1b|0|300|fixed_0.30|0.3|84.9882 ± 2.4162|85.8195 ± 1.7100|91.8682 ± 1.4001|92.3619 ± 0.9906|-0.8313|
|N3|E1b|0|300|selected|0.25|85.6035 ± 2.0786|85.9800 ± 1.2671|92.2311 ± 1.1981|92.4579 ± 0.7285|-0.3766|
|N3|E1b|0|300|fixed_0.30|0.3|84.9882 ± 2.4162|85.8195 ± 1.7100|91.8682 ± 1.4001|92.3619 ± 0.9906|-0.8313|
|prototype|E1b|0|500|selected|0.4|84.3817 ± 2.0722|84.4674 ± 1.4717|91.5168 ± 1.2176|91.5746 ± 0.8605|-0.0858|
|prototype|E1b|0|500|fixed_0.30|0.3|83.1250 ± 2.1380|82.6007 ± 1.6039|90.7713 ± 1.2817|90.4650 ± 0.9668|0.5243|
|N2|E1b|0|500|selected|0.25|84.7202 ± 1.9566|84.9586 ± 1.1149|91.7171 ± 1.1378|91.8648 ± 0.6503|-0.2384|
|N2|E1b|0|500|fixed_0.30|0.3|84.0655 ± 2.6469|85.0085 ± 1.6483|91.3226 ± 1.5520|91.8904 ± 0.9630|-0.9429|
|N3|E1b|0|500|selected|0.25|84.7202 ± 1.9566|84.9586 ± 1.1149|91.7171 ± 1.1378|91.8648 ± 0.6503|-0.2384|
|N3|E1b|0|500|fixed_0.30|0.3|84.0655 ± 2.6469|85.0085 ± 1.6483|91.3226 ± 1.5520|91.8904 ± 0.9630|-0.9429|
|prototype|E1b|1|0|selected|0.4|72.2659 ± 2.9284|74.4239 ± 3.2315|83.8694 ± 1.9873|85.3070 ± 2.1422|-2.1580|
|prototype|E1b|1|0|fixed_0.30|0.3|81.5840 ± 2.4566|82.9496 ± 2.8221|89.8396 ± 1.4939|90.6607 ± 1.6906|-1.3656|
|N2|E1b|1|0|selected|0.25|85.3144 ± 1.6984|85.1875 ± 1.9002|92.0670 ± 0.9896|91.9929 ± 1.1015|0.1270|
|N2|E1b|1|0|fixed_0.30|0.3|85.6270 ± 1.9100|85.7146 ± 1.9537|92.2466 ± 1.1031|92.2990 ± 1.1231|-0.0877|
|N3|E1b|1|0|selected|0.25|85.3144 ± 1.6984|85.1875 ± 1.9002|92.0670 ± 0.9896|91.9929 ± 1.1015|0.1270|
|N3|E1b|1|0|fixed_0.30|0.3|85.6270 ± 1.9100|85.7146 ± 1.9537|92.2466 ± 1.1031|92.2990 ± 1.1231|-0.0877|
|prototype|E1b|1|300|selected|0.4|84.8772 ± 2.1281|85.1592 ± 1.6800|91.8069 ± 1.2466|91.9782 ± 0.9720|-0.2820|
|prototype|E1b|1|300|fixed_0.30|0.3|84.2712 ± 2.1542|84.2091 ± 1.8936|91.4507 ± 1.2748|91.4191 ± 1.1168|0.0621|
|N2|E1b|1|300|selected|0.25|85.6923 ± 2.1065|86.2271 ± 1.1740|92.2823 ± 1.2149|92.6011 ± 0.6733|-0.5348|
|N2|E1b|1|300|fixed_0.30|0.3|85.0241 ± 2.3799|85.9133 ± 1.6182|91.8897 ± 1.3791|92.4169 ± 0.9360|-0.8892|
|N3|E1b|1|300|selected|0.25|85.6923 ± 2.1065|86.2271 ± 1.1740|92.2823 ± 1.2149|92.6011 ± 0.6733|-0.5348|
|N3|E1b|1|300|fixed_0.30|0.3|85.0241 ± 2.3799|85.9133 ± 1.6182|91.8897 ± 1.3791|92.4169 ± 0.9360|-0.8892|
|prototype|E1b|1|500|selected|0.4|85.1751 ± 2.1477|85.4996 ± 1.7098|91.9808 ± 1.2531|92.1762 ± 0.9867|-0.3245|
|prototype|E1b|1|500|fixed_0.30|0.3|83.9987 ± 2.2882|83.8332 ± 1.8874|91.2881 ± 1.3598|91.1971 ± 1.1199|0.1654|
|N2|E1b|1|500|selected|0.25|85.1370 ± 2.0979|85.7097 ± 1.2620|91.9593 ± 1.2132|92.3013 ± 0.7294|-0.5726|
|N2|E1b|1|500|fixed_0.30|0.3|84.1664 ± 2.5953|85.2340 ± 1.7833|91.3830 ± 1.5162|92.0209 ± 1.0436|-1.0675|
|N3|E1b|1|500|selected|0.25|85.1370 ± 2.0979|85.7097 ± 1.2620|91.9593 ± 1.2132|92.3013 ± 0.7294|-0.5726|
|N3|E1b|1|500|fixed_0.30|0.3|84.1664 ± 2.5953|85.2340 ± 1.7833|91.3830 ± 1.5162|92.0209 ± 1.0436|-1.0675|

## Pass comparisons (prototype, selected thresholds only)

|Seed|Batch|Mean gain|Patients improved|Per-patient IoU gains (2,18,23,27)|Pass|
|---:|---:|---:|---:|---|---|
|0|300|-1.0506|0/4|{'2': -1.9778446310227196, '18': -1.2863145699776766, '23': -0.809025297362922, '27': -0.12938744927534174}|False|
|0|500|-2.1375|0/4|{'2': -3.4803809893509907, '18': -1.4693468062065023, '23': -2.61476731085439, '27': -0.9856188959394956}|False|
|1|300|-1.4457|0/4|{'2': -2.380458308051871, '18': -1.0777193645276242, '23': -1.5280857031918345, '27': -0.7966129245444478}|False|
|1|500|-1.1054|0/4|{'2': -2.05926223973033, '18': -0.47941670478776643, '23': -1.537257945011163, '27': -0.34549466460219946}|False|

n=4 gives very low power. No confidence intervals computed; a pass is only a signal requiring external evaluation.

## Per-patient results

|Readout/model/seed/batch/operating point|Scope|Patient|IoU|Dice|
|---|---|---:|---:|---:|
|prototype/E0/0/0/selected|fit|1|89.9693|94.7198|
|prototype/E0/0/0/selected|fit|10|86.8716|92.9746|
|prototype/E0/0/0/selected|fit|14|83.8351|91.2068|
|prototype/E0/0/0/selected|fit|16|86.0988|92.5302|
|prototype/E0/0/0/selected|fit|19|85.8027|92.3589|
|prototype/E0/0/0/selected|fit|21|86.4261|92.7189|
|prototype/E0/0/0/selected|fit|22|88.1528|93.7034|
|prototype/E0/0/0/selected|fit|24|85.3238|92.0808|
|prototype/E0/0/0/selected|fit|25|86.8491|92.9618|
|prototype/E0/0/0/selected|fit|26|86.7513|92.9057|
|prototype/E0/0/0/selected|fit|28|86.0062|92.4767|
|prototype/E0/0/0/selected|fit|29|84.4199|91.5518|
|prototype/E0/0/0/selected|heldout|2|90.0252|94.7508|
|prototype/E0/0/0/selected|heldout|18|85.7922|92.3529|
|prototype/E0/0/0/selected|heldout|23|85.7331|92.3186|
|prototype/E0/0/0/selected|heldout|27|84.8691|91.8154|
|prototype/E0/0/0/fixed_0.30|fit|1|84.8491|91.8036|
|prototype/E0/0/0/fixed_0.30|fit|10|81.3840|89.7367|
|prototype/E0/0/0/fixed_0.30|fit|14|77.0066|87.0099|
|prototype/E0/0/0/fixed_0.30|fit|16|83.3540|90.9214|
|prototype/E0/0/0/fixed_0.30|fit|19|79.1068|88.3348|
|prototype/E0/0/0/fixed_0.30|fit|21|85.0031|91.8937|
|prototype/E0/0/0/fixed_0.30|fit|22|84.1953|91.4196|
|prototype/E0/0/0/fixed_0.30|fit|24|80.2626|89.0508|
|prototype/E0/0/0/fixed_0.30|fit|25|80.7222|89.3329|
|prototype/E0/0/0/fixed_0.30|fit|26|81.6425|89.8936|
|prototype/E0/0/0/fixed_0.30|fit|28|79.5083|88.5846|
|prototype/E0/0/0/fixed_0.30|fit|29|81.9740|90.0942|
|prototype/E0/0/0/fixed_0.30|heldout|2|85.9767|92.4597|
|prototype/E0/0/0/fixed_0.30|heldout|18|79.5561|88.6142|
|prototype/E0/0/0/fixed_0.30|heldout|23|84.3870|91.5325|
|prototype/E0/0/0/fixed_0.30|heldout|27|81.8786|90.0366|
|N2/E0/0/0/selected|fit|1|88.5698|93.9385|
|N2/E0/0/0/selected|fit|10|86.4267|92.7192|
|N2/E0/0/0/selected|fit|14|83.7059|91.1303|
|N2/E0/0/0/selected|fit|16|84.8673|91.8143|
|N2/E0/0/0/selected|fit|19|85.1122|91.9574|
|N2/E0/0/0/selected|fit|21|88.3992|93.8424|
|N2/E0/0/0/selected|fit|22|87.5479|93.3606|
|N2/E0/0/0/selected|fit|24|83.9244|91.2596|
|N2/E0/0/0/selected|fit|25|84.7231|91.7298|
|N2/E0/0/0/selected|fit|26|86.2445|92.6143|
|N2/E0/0/0/selected|fit|28|83.8295|91.2035|
|N2/E0/0/0/selected|fit|29|83.5770|91.0539|
|N2/E0/0/0/selected|heldout|2|88.3056|93.7897|
|N2/E0/0/0/selected|heldout|18|84.4762|91.5849|
|N2/E0/0/0/selected|heldout|23|85.0205|91.9039|
|N2/E0/0/0/selected|heldout|27|84.6556|91.6903|
|N2/E0/0/0/fixed_0.30|fit|1|88.5698|93.9385|
|N2/E0/0/0/fixed_0.30|fit|10|86.4267|92.7192|
|N2/E0/0/0/fixed_0.30|fit|14|83.7059|91.1303|
|N2/E0/0/0/fixed_0.30|fit|16|84.8673|91.8143|
|N2/E0/0/0/fixed_0.30|fit|19|85.1122|91.9574|
|N2/E0/0/0/fixed_0.30|fit|21|88.3992|93.8424|
|N2/E0/0/0/fixed_0.30|fit|22|87.5479|93.3606|
|N2/E0/0/0/fixed_0.30|fit|24|83.9244|91.2596|
|N2/E0/0/0/fixed_0.30|fit|25|84.7231|91.7298|
|N2/E0/0/0/fixed_0.30|fit|26|86.2445|92.6143|
|N2/E0/0/0/fixed_0.30|fit|28|83.8295|91.2035|
|N2/E0/0/0/fixed_0.30|fit|29|83.5770|91.0539|
|N2/E0/0/0/fixed_0.30|heldout|2|88.3056|93.7897|
|N2/E0/0/0/fixed_0.30|heldout|18|84.4762|91.5849|
|N2/E0/0/0/fixed_0.30|heldout|23|85.0205|91.9039|
|N2/E0/0/0/fixed_0.30|heldout|27|84.6556|91.6903|
|N3/E0/0/0/selected|fit|1|88.5698|93.9385|
|N3/E0/0/0/selected|fit|10|86.4267|92.7192|
|N3/E0/0/0/selected|fit|14|83.7059|91.1303|
|N3/E0/0/0/selected|fit|16|84.8673|91.8143|
|N3/E0/0/0/selected|fit|19|85.1122|91.9574|
|N3/E0/0/0/selected|fit|21|88.3992|93.8424|
|N3/E0/0/0/selected|fit|22|87.5479|93.3606|
|N3/E0/0/0/selected|fit|24|83.9244|91.2596|
|N3/E0/0/0/selected|fit|25|84.7231|91.7298|
|N3/E0/0/0/selected|fit|26|86.2445|92.6143|
|N3/E0/0/0/selected|fit|28|83.8295|91.2035|
|N3/E0/0/0/selected|fit|29|83.5770|91.0539|
|N3/E0/0/0/selected|heldout|2|88.3056|93.7897|
|N3/E0/0/0/selected|heldout|18|84.4762|91.5849|
|N3/E0/0/0/selected|heldout|23|85.0205|91.9039|
|N3/E0/0/0/selected|heldout|27|84.6556|91.6903|
|N3/E0/0/0/fixed_0.30|fit|1|88.5698|93.9385|
|N3/E0/0/0/fixed_0.30|fit|10|86.4267|92.7192|
|N3/E0/0/0/fixed_0.30|fit|14|83.7059|91.1303|
|N3/E0/0/0/fixed_0.30|fit|16|84.8673|91.8143|
|N3/E0/0/0/fixed_0.30|fit|19|85.1122|91.9574|
|N3/E0/0/0/fixed_0.30|fit|21|88.3992|93.8424|
|N3/E0/0/0/fixed_0.30|fit|22|87.5479|93.3606|
|N3/E0/0/0/fixed_0.30|fit|24|83.9244|91.2596|
|N3/E0/0/0/fixed_0.30|fit|25|84.7231|91.7298|
|N3/E0/0/0/fixed_0.30|fit|26|86.2445|92.6143|
|N3/E0/0/0/fixed_0.30|fit|28|83.8295|91.2035|
|N3/E0/0/0/fixed_0.30|fit|29|83.5770|91.0539|
|N3/E0/0/0/fixed_0.30|heldout|2|88.3056|93.7897|
|N3/E0/0/0/fixed_0.30|heldout|18|84.4762|91.5849|
|N3/E0/0/0/fixed_0.30|heldout|23|85.0205|91.9039|
|N3/E0/0/0/fixed_0.30|heldout|27|84.6556|91.6903|
|prototype/E0/1/0/selected|fit|1|89.9693|94.7198|
|prototype/E0/1/0/selected|fit|10|86.8716|92.9746|
|prototype/E0/1/0/selected|fit|14|83.8351|91.2068|
|prototype/E0/1/0/selected|fit|16|86.0988|92.5302|
|prototype/E0/1/0/selected|fit|19|85.8027|92.3589|
|prototype/E0/1/0/selected|fit|21|86.4261|92.7189|
|prototype/E0/1/0/selected|fit|22|88.1528|93.7034|
|prototype/E0/1/0/selected|fit|24|85.3238|92.0808|
|prototype/E0/1/0/selected|fit|25|86.8491|92.9618|
|prototype/E0/1/0/selected|fit|26|86.7513|92.9057|
|prototype/E0/1/0/selected|fit|28|86.0062|92.4767|
|prototype/E0/1/0/selected|fit|29|84.4199|91.5518|
|prototype/E0/1/0/selected|heldout|2|90.0252|94.7508|
|prototype/E0/1/0/selected|heldout|18|85.7922|92.3529|
|prototype/E0/1/0/selected|heldout|23|85.7331|92.3186|
|prototype/E0/1/0/selected|heldout|27|84.8691|91.8154|
|prototype/E0/1/0/fixed_0.30|fit|1|84.8491|91.8036|
|prototype/E0/1/0/fixed_0.30|fit|10|81.3840|89.7367|
|prototype/E0/1/0/fixed_0.30|fit|14|77.0066|87.0099|
|prototype/E0/1/0/fixed_0.30|fit|16|83.3540|90.9214|
|prototype/E0/1/0/fixed_0.30|fit|19|79.1068|88.3348|
|prototype/E0/1/0/fixed_0.30|fit|21|85.0031|91.8937|
|prototype/E0/1/0/fixed_0.30|fit|22|84.1953|91.4196|
|prototype/E0/1/0/fixed_0.30|fit|24|80.2626|89.0508|
|prototype/E0/1/0/fixed_0.30|fit|25|80.7222|89.3329|
|prototype/E0/1/0/fixed_0.30|fit|26|81.6425|89.8936|
|prototype/E0/1/0/fixed_0.30|fit|28|79.5083|88.5846|
|prototype/E0/1/0/fixed_0.30|fit|29|81.9740|90.0942|
|prototype/E0/1/0/fixed_0.30|heldout|2|85.9767|92.4597|
|prototype/E0/1/0/fixed_0.30|heldout|18|79.5561|88.6142|
|prototype/E0/1/0/fixed_0.30|heldout|23|84.3870|91.5325|
|prototype/E0/1/0/fixed_0.30|heldout|27|81.8786|90.0366|
|N2/E0/1/0/selected|fit|1|88.7381|94.0331|
|N2/E0/1/0/selected|fit|10|86.2884|92.6396|
|N2/E0/1/0/selected|fit|14|83.5085|91.0132|
|N2/E0/1/0/selected|fit|16|85.0879|91.9432|
|N2/E0/1/0/selected|fit|19|84.8852|91.8247|
|N2/E0/1/0/selected|fit|21|88.6870|94.0044|
|N2/E0/1/0/selected|fit|22|87.6147|93.3985|
|N2/E0/1/0/selected|fit|24|83.9372|91.2672|
|N2/E0/1/0/selected|fit|25|84.8144|91.7833|
|N2/E0/1/0/selected|fit|26|86.4820|92.7510|
|N2/E0/1/0/selected|fit|28|83.7025|91.1283|
|N2/E0/1/0/selected|fit|29|83.7779|91.1730|
|N2/E0/1/0/selected|heldout|2|88.5673|93.9371|
|N2/E0/1/0/selected|heldout|18|84.1910|91.4171|
|N2/E0/1/0/selected|heldout|23|85.2833|92.0572|
|N2/E0/1/0/selected|heldout|27|84.8169|91.7848|
|N2/E0/1/0/fixed_0.30|fit|1|88.7381|94.0331|
|N2/E0/1/0/fixed_0.30|fit|10|86.2884|92.6396|
|N2/E0/1/0/fixed_0.30|fit|14|83.5085|91.0132|
|N2/E0/1/0/fixed_0.30|fit|16|85.0879|91.9432|
|N2/E0/1/0/fixed_0.30|fit|19|84.8852|91.8247|
|N2/E0/1/0/fixed_0.30|fit|21|88.6870|94.0044|
|N2/E0/1/0/fixed_0.30|fit|22|87.6147|93.3985|
|N2/E0/1/0/fixed_0.30|fit|24|83.9372|91.2672|
|N2/E0/1/0/fixed_0.30|fit|25|84.8144|91.7833|
|N2/E0/1/0/fixed_0.30|fit|26|86.4820|92.7510|
|N2/E0/1/0/fixed_0.30|fit|28|83.7025|91.1283|
|N2/E0/1/0/fixed_0.30|fit|29|83.7779|91.1730|
|N2/E0/1/0/fixed_0.30|heldout|2|88.5673|93.9371|
|N2/E0/1/0/fixed_0.30|heldout|18|84.1910|91.4171|
|N2/E0/1/0/fixed_0.30|heldout|23|85.2833|92.0572|
|N2/E0/1/0/fixed_0.30|heldout|27|84.8169|91.7848|
|N3/E0/1/0/selected|fit|1|88.7381|94.0331|
|N3/E0/1/0/selected|fit|10|86.2884|92.6396|
|N3/E0/1/0/selected|fit|14|83.5085|91.0132|
|N3/E0/1/0/selected|fit|16|85.0879|91.9432|
|N3/E0/1/0/selected|fit|19|84.8852|91.8247|
|N3/E0/1/0/selected|fit|21|88.6870|94.0044|
|N3/E0/1/0/selected|fit|22|87.6147|93.3985|
|N3/E0/1/0/selected|fit|24|83.9372|91.2672|
|N3/E0/1/0/selected|fit|25|84.8144|91.7833|
|N3/E0/1/0/selected|fit|26|86.4820|92.7510|
|N3/E0/1/0/selected|fit|28|83.7025|91.1283|
|N3/E0/1/0/selected|fit|29|83.7779|91.1730|
|N3/E0/1/0/selected|heldout|2|88.5673|93.9371|
|N3/E0/1/0/selected|heldout|18|84.1910|91.4171|
|N3/E0/1/0/selected|heldout|23|85.2833|92.0572|
|N3/E0/1/0/selected|heldout|27|84.8169|91.7848|
|N3/E0/1/0/fixed_0.30|fit|1|88.7381|94.0331|
|N3/E0/1/0/fixed_0.30|fit|10|86.2884|92.6396|
|N3/E0/1/0/fixed_0.30|fit|14|83.5085|91.0132|
|N3/E0/1/0/fixed_0.30|fit|16|85.0879|91.9432|
|N3/E0/1/0/fixed_0.30|fit|19|84.8852|91.8247|
|N3/E0/1/0/fixed_0.30|fit|21|88.6870|94.0044|
|N3/E0/1/0/fixed_0.30|fit|22|87.6147|93.3985|
|N3/E0/1/0/fixed_0.30|fit|24|83.9372|91.2672|
|N3/E0/1/0/fixed_0.30|fit|25|84.8144|91.7833|
|N3/E0/1/0/fixed_0.30|fit|26|86.4820|92.7510|
|N3/E0/1/0/fixed_0.30|fit|28|83.7025|91.1283|
|N3/E0/1/0/fixed_0.30|fit|29|83.7779|91.1730|
|N3/E0/1/0/fixed_0.30|heldout|2|88.5673|93.9371|
|N3/E0/1/0/fixed_0.30|heldout|18|84.1910|91.4171|
|N3/E0/1/0/fixed_0.30|heldout|23|85.2833|92.0572|
|N3/E0/1/0/fixed_0.30|heldout|27|84.8169|91.7848|
|prototype/E1b/0/0/selected|fit|1|75.4846|86.0299|
|prototype/E1b/0/0/selected|fit|10|72.1167|83.7997|
|prototype/E1b/0/0/selected|fit|14|66.5412|79.9096|
|prototype/E1b/0/0/selected|fit|16|74.9041|85.6516|
|prototype/E1b/0/0/selected|fit|19|69.2058|81.8008|
|prototype/E1b/0/0/selected|fit|21|75.8452|86.2636|
|prototype/E1b/0/0/selected|fit|22|75.6102|86.1114|
|prototype/E1b/0/0/selected|fit|24|70.8430|82.9335|
|prototype/E1b/0/0/selected|fit|25|71.3207|83.2598|
|prototype/E1b/0/0/selected|fit|26|72.2598|83.8963|
|prototype/E1b/0/0/selected|fit|28|69.6784|82.1300|
|prototype/E1b/0/0/selected|fit|29|73.3807|84.6469|
|prototype/E1b/0/0/selected|heldout|2|77.1710|87.1147|
|prototype/E1b/0/0/selected|heldout|18|70.1952|82.4879|
|prototype/E1b/0/0/selected|heldout|23|76.7140|86.8228|
|prototype/E1b/0/0/selected|heldout|27|73.6153|84.8028|
|prototype/E1b/0/0/fixed_0.30|fit|1|84.8491|91.8036|
|prototype/E1b/0/0/fixed_0.30|fit|10|81.3840|89.7367|
|prototype/E1b/0/0/fixed_0.30|fit|14|77.0066|87.0099|
|prototype/E1b/0/0/fixed_0.30|fit|16|83.3540|90.9214|
|prototype/E1b/0/0/fixed_0.30|fit|19|79.1068|88.3348|
|prototype/E1b/0/0/fixed_0.30|fit|21|85.0031|91.8937|
|prototype/E1b/0/0/fixed_0.30|fit|22|84.1953|91.4196|
|prototype/E1b/0/0/fixed_0.30|fit|24|80.2626|89.0508|
|prototype/E1b/0/0/fixed_0.30|fit|25|80.7222|89.3329|
|prototype/E1b/0/0/fixed_0.30|fit|26|81.6425|89.8936|
|prototype/E1b/0/0/fixed_0.30|fit|28|79.5083|88.5846|
|prototype/E1b/0/0/fixed_0.30|fit|29|81.9740|90.0942|
|prototype/E1b/0/0/fixed_0.30|heldout|2|85.9767|92.4597|
|prototype/E1b/0/0/fixed_0.30|heldout|18|79.5561|88.6142|
|prototype/E1b/0/0/fixed_0.30|heldout|23|84.3870|91.5325|
|prototype/E1b/0/0/fixed_0.30|heldout|27|81.8786|90.0366|
|N2/E1b/0/0/selected|fit|1|88.1691|93.7126|
|N2/E1b/0/0/selected|fit|10|86.4867|92.7538|
|N2/E1b/0/0/selected|fit|14|84.1730|91.4065|
|N2/E1b/0/0/selected|fit|16|83.5362|91.0297|
|N2/E1b/0/0/selected|fit|19|85.9135|92.4231|
|N2/E1b/0/0/selected|fit|21|85.4079|92.1297|
|N2/E1b/0/0/selected|fit|22|86.6662|92.8569|
|N2/E1b/0/0/selected|fit|24|83.6081|91.0723|
|N2/E1b/0/0/selected|fit|25|85.1069|91.9543|
|N2/E1b/0/0/selected|fit|26|85.6856|92.2910|
|N2/E1b/0/0/selected|fit|28|84.4183|91.5509|
|N2/E1b/0/0/selected|fit|29|81.9775|90.0963|
|N2/E1b/0/0/selected|heldout|2|87.3576|93.2523|
|N2/E1b/0/0/selected|heldout|18|85.3214|92.0794|
|N2/E1b/0/0/selected|heldout|23|83.4888|91.0015|
|N2/E1b/0/0/selected|heldout|27|83.6858|91.1184|
|N2/E1b/0/0/fixed_0.30|fit|1|88.5698|93.9385|
|N2/E1b/0/0/fixed_0.30|fit|10|86.4267|92.7192|
|N2/E1b/0/0/fixed_0.30|fit|14|83.7059|91.1303|
|N2/E1b/0/0/fixed_0.30|fit|16|84.8673|91.8143|
|N2/E1b/0/0/fixed_0.30|fit|19|85.1122|91.9574|
|N2/E1b/0/0/fixed_0.30|fit|21|88.3992|93.8424|
|N2/E1b/0/0/fixed_0.30|fit|22|87.5479|93.3606|
|N2/E1b/0/0/fixed_0.30|fit|24|83.9244|91.2596|
|N2/E1b/0/0/fixed_0.30|fit|25|84.7231|91.7298|
|N2/E1b/0/0/fixed_0.30|fit|26|86.2445|92.6143|
|N2/E1b/0/0/fixed_0.30|fit|28|83.8295|91.2035|
|N2/E1b/0/0/fixed_0.30|fit|29|83.5770|91.0539|
|N2/E1b/0/0/fixed_0.30|heldout|2|88.3056|93.7897|
|N2/E1b/0/0/fixed_0.30|heldout|18|84.4762|91.5849|
|N2/E1b/0/0/fixed_0.30|heldout|23|85.0205|91.9039|
|N2/E1b/0/0/fixed_0.30|heldout|27|84.6556|91.6903|
|N3/E1b/0/0/selected|fit|1|88.1691|93.7126|
|N3/E1b/0/0/selected|fit|10|86.4867|92.7538|
|N3/E1b/0/0/selected|fit|14|84.1730|91.4065|
|N3/E1b/0/0/selected|fit|16|83.5362|91.0297|
|N3/E1b/0/0/selected|fit|19|85.9135|92.4231|
|N3/E1b/0/0/selected|fit|21|85.4079|92.1297|
|N3/E1b/0/0/selected|fit|22|86.6662|92.8569|
|N3/E1b/0/0/selected|fit|24|83.6081|91.0723|
|N3/E1b/0/0/selected|fit|25|85.1069|91.9543|
|N3/E1b/0/0/selected|fit|26|85.6856|92.2910|
|N3/E1b/0/0/selected|fit|28|84.4183|91.5509|
|N3/E1b/0/0/selected|fit|29|81.9775|90.0963|
|N3/E1b/0/0/selected|heldout|2|87.3576|93.2523|
|N3/E1b/0/0/selected|heldout|18|85.3214|92.0794|
|N3/E1b/0/0/selected|heldout|23|83.4888|91.0015|
|N3/E1b/0/0/selected|heldout|27|83.6858|91.1184|
|N3/E1b/0/0/fixed_0.30|fit|1|88.5698|93.9385|
|N3/E1b/0/0/fixed_0.30|fit|10|86.4267|92.7192|
|N3/E1b/0/0/fixed_0.30|fit|14|83.7059|91.1303|
|N3/E1b/0/0/fixed_0.30|fit|16|84.8673|91.8143|
|N3/E1b/0/0/fixed_0.30|fit|19|85.1122|91.9574|
|N3/E1b/0/0/fixed_0.30|fit|21|88.3992|93.8424|
|N3/E1b/0/0/fixed_0.30|fit|22|87.5479|93.3606|
|N3/E1b/0/0/fixed_0.30|fit|24|83.9244|91.2596|
|N3/E1b/0/0/fixed_0.30|fit|25|84.7231|91.7298|
|N3/E1b/0/0/fixed_0.30|fit|26|86.2445|92.6143|
|N3/E1b/0/0/fixed_0.30|fit|28|83.8295|91.2035|
|N3/E1b/0/0/fixed_0.30|fit|29|83.5770|91.0539|
|N3/E1b/0/0/fixed_0.30|heldout|2|88.3056|93.7897|
|N3/E1b/0/0/fixed_0.30|heldout|18|84.4762|91.5849|
|N3/E1b/0/0/fixed_0.30|heldout|23|85.0205|91.9039|
|N3/E1b/0/0/fixed_0.30|heldout|27|84.6556|91.6903|
|prototype/E1b/0/300/selected|fit|1|88.6871|94.0044|
|prototype/E1b/0/300/selected|fit|10|86.2787|92.6340|
|prototype/E1b/0/300/selected|fit|14|82.0085|90.1151|
|prototype/E1b/0/300/selected|fit|16|84.9038|91.8356|
|prototype/E1b/0/300/selected|fit|19|84.3800|91.5283|
|prototype/E1b/0/300/selected|fit|21|88.1632|93.7093|
|prototype/E1b/0/300/selected|fit|22|87.0140|93.0561|
|prototype/E1b/0/300/selected|fit|24|82.8563|90.6245|
|prototype/E1b/0/300/selected|fit|25|85.6892|92.2932|
|prototype/E1b/0/300/selected|fit|26|85.4814|92.1724|
|prototype/E1b/0/300/selected|fit|28|83.5810|91.0563|
|prototype/E1b/0/300/selected|fit|29|82.7120|90.5381|
|prototype/E1b/0/300/selected|heldout|2|88.0474|93.6438|
|prototype/E1b/0/300/selected|heldout|18|84.5059|91.6024|
|prototype/E1b/0/300/selected|heldout|23|84.9241|91.8475|
|prototype/E1b/0/300/selected|heldout|27|84.7397|91.7396|
|prototype/E1b/0/300/fixed_0.30|fit|1|87.7139|93.4549|
|prototype/E1b/0/300/fixed_0.30|fit|10|86.2313|92.6067|
|prototype/E1b/0/300/fixed_0.30|fit|14|82.5773|90.4574|
|prototype/E1b/0/300/fixed_0.30|fit|16|83.4471|90.9768|
|prototype/E1b/0/300/fixed_0.30|fit|19|84.9103|91.8394|
|prototype/E1b/0/300/fixed_0.30|fit|21|87.6537|93.4207|
|prototype/E1b/0/300/fixed_0.30|fit|22|85.7599|92.3341|
|prototype/E1b/0/300/fixed_0.30|fit|24|82.4531|90.3828|
|prototype/E1b/0/300/fixed_0.30|fit|25|86.3255|92.6610|
|prototype/E1b/0/300/fixed_0.30|fit|26|85.2912|92.0618|
|prototype/E1b/0/300/fixed_0.30|fit|28|83.7668|91.1664|
|prototype/E1b/0/300/fixed_0.30|fit|29|80.6677|89.2995|
|prototype/E1b/0/300/fixed_0.30|heldout|2|86.7070|92.8803|
|prototype/E1b/0/300/fixed_0.30|heldout|18|85.3037|92.0691|
|prototype/E1b/0/300/fixed_0.30|heldout|23|83.1950|90.8267|
|prototype/E1b/0/300/fixed_0.30|heldout|27|84.1360|91.3846|
|N2/E1b/0/300/selected|fit|1|88.2546|93.7609|
|N2/E1b/0/300/selected|fit|10|85.5061|92.1868|
|N2/E1b/0/300/selected|fit|14|82.9192|90.6621|
|N2/E1b/0/300/selected|fit|16|85.9932|92.4692|
|N2/E1b/0/300/selected|fit|19|85.0473|91.9196|
|N2/E1b/0/300/selected|fit|21|90.0838|94.7832|
|N2/E1b/0/300/selected|fit|22|86.8300|92.9508|
|N2/E1b/0/300/selected|fit|24|83.3601|90.9250|
|N2/E1b/0/300/selected|fit|25|85.3934|92.1213|
|N2/E1b/0/300/selected|fit|26|85.9361|92.4362|
|N2/E1b/0/300/selected|fit|28|84.5286|91.6157|
|N2/E1b/0/300/selected|fit|29|83.3891|90.9423|
|N2/E1b/0/300/selected|heldout|2|87.8300|93.5207|
|N2/E1b/0/300/selected|heldout|18|85.0063|91.8955|
|N2/E1b/0/300/selected|heldout|23|85.3651|92.1048|
|N2/E1b/0/300/selected|heldout|27|85.7188|92.3103|
|N2/E1b/0/300/fixed_0.30|fit|1|87.9212|93.5724|
|N2/E1b/0/300/fixed_0.30|fit|10|84.4488|91.5688|
|N2/E1b/0/300/fixed_0.30|fit|14|81.5193|89.8189|
|N2/E1b/0/300/fixed_0.30|fit|16|86.3568|92.6790|
|N2/E1b/0/300/fixed_0.30|fit|19|83.4583|90.9834|
|N2/E1b/0/300/fixed_0.30|fit|21|90.1326|94.8103|
|N2/E1b/0/300/fixed_0.30|fit|22|86.7134|92.8840|
|N2/E1b/0/300/fixed_0.30|fit|24|82.8917|90.6456|
|N2/E1b/0/300/fixed_0.30|fit|25|83.7479|91.1552|
|N2/E1b/0/300/fixed_0.30|fit|26|85.2811|92.0559|
|N2/E1b/0/300/fixed_0.30|fit|28|83.3305|90.9074|
|N2/E1b/0/300/fixed_0.30|fit|29|84.0568|91.3379|
|N2/E1b/0/300/fixed_0.30|heldout|2|87.9121|93.5673|
|N2/E1b/0/300/fixed_0.30|heldout|18|83.7290|91.1440|
|N2/E1b/0/300/fixed_0.30|heldout|23|85.7102|92.3053|
|N2/E1b/0/300/fixed_0.30|heldout|27|85.9268|92.4308|
|N3/E1b/0/300/selected|fit|1|88.2546|93.7609|
|N3/E1b/0/300/selected|fit|10|85.5061|92.1868|
|N3/E1b/0/300/selected|fit|14|82.9192|90.6621|
|N3/E1b/0/300/selected|fit|16|85.9932|92.4692|
|N3/E1b/0/300/selected|fit|19|85.0473|91.9196|
|N3/E1b/0/300/selected|fit|21|90.0838|94.7832|
|N3/E1b/0/300/selected|fit|22|86.8300|92.9508|
|N3/E1b/0/300/selected|fit|24|83.3601|90.9250|
|N3/E1b/0/300/selected|fit|25|85.3934|92.1213|
|N3/E1b/0/300/selected|fit|26|85.9361|92.4362|
|N3/E1b/0/300/selected|fit|28|84.5286|91.6157|
|N3/E1b/0/300/selected|fit|29|83.3891|90.9423|
|N3/E1b/0/300/selected|heldout|2|87.8300|93.5207|
|N3/E1b/0/300/selected|heldout|18|85.0063|91.8955|
|N3/E1b/0/300/selected|heldout|23|85.3651|92.1048|
|N3/E1b/0/300/selected|heldout|27|85.7188|92.3103|
|N3/E1b/0/300/fixed_0.30|fit|1|87.9212|93.5724|
|N3/E1b/0/300/fixed_0.30|fit|10|84.4488|91.5688|
|N3/E1b/0/300/fixed_0.30|fit|14|81.5193|89.8189|
|N3/E1b/0/300/fixed_0.30|fit|16|86.3568|92.6790|
|N3/E1b/0/300/fixed_0.30|fit|19|83.4583|90.9834|
|N3/E1b/0/300/fixed_0.30|fit|21|90.1326|94.8103|
|N3/E1b/0/300/fixed_0.30|fit|22|86.7134|92.8840|
|N3/E1b/0/300/fixed_0.30|fit|24|82.8917|90.6456|
|N3/E1b/0/300/fixed_0.30|fit|25|83.7479|91.1552|
|N3/E1b/0/300/fixed_0.30|fit|26|85.2811|92.0559|
|N3/E1b/0/300/fixed_0.30|fit|28|83.3305|90.9074|
|N3/E1b/0/300/fixed_0.30|fit|29|84.0568|91.3379|
|N3/E1b/0/300/fixed_0.30|heldout|2|87.9121|93.5673|
|N3/E1b/0/300/fixed_0.30|heldout|18|83.7290|91.1440|
|N3/E1b/0/300/fixed_0.30|heldout|23|85.7102|92.3053|
|N3/E1b/0/300/fixed_0.30|heldout|27|85.9268|92.4308|
|prototype/E1b/0/500/selected|fit|1|87.6879|93.4401|
|prototype/E1b/0/500/selected|fit|10|86.0308|92.4909|
|prototype/E1b/0/500/selected|fit|14|81.6917|89.9235|
|prototype/E1b/0/500/selected|fit|16|83.1323|90.7893|
|prototype/E1b/0/500/selected|fit|19|83.5516|91.0388|
|prototype/E1b/0/500/selected|fit|21|86.8234|92.9470|
|prototype/E1b/0/500/selected|fit|22|86.5354|92.7818|
|prototype/E1b/0/500/selected|fit|24|82.3194|90.3024|
|prototype/E1b/0/500/selected|fit|25|84.9522|91.8640|
|prototype/E1b/0/500/selected|fit|26|84.8826|91.8233|
|prototype/E1b/0/500/selected|fit|28|83.3476|90.9176|
|prototype/E1b/0/500/selected|fit|29|81.6249|89.8830|
|prototype/E1b/0/500/selected|heldout|2|86.5449|92.7872|
|prototype/E1b/0/500/selected|heldout|18|84.3229|91.4948|
|prototype/E1b/0/500/selected|heldout|23|83.1183|90.7810|
|prototype/E1b/0/500/selected|heldout|27|83.8835|91.2355|
|prototype/E1b/0/500/fixed_0.30|fit|1|85.8696|92.3977|
|prototype/E1b/0/500/fixed_0.30|fit|10|84.9462|91.8604|
|prototype/E1b/0/500/fixed_0.30|fit|14|81.3723|89.7296|
|prototype/E1b/0/500/fixed_0.30|fit|16|80.5920|89.2531|
|prototype/E1b/0/500/fixed_0.30|fit|19|83.3232|90.9031|
|prototype/E1b/0/500/fixed_0.30|fit|21|84.8344|91.7950|
|prototype/E1b/0/500/fixed_0.30|fit|22|84.1222|91.3765|
|prototype/E1b/0/500/fixed_0.30|fit|24|81.2184|89.6359|
|prototype/E1b/0/500/fixed_0.30|fit|25|85.4653|92.1631|
|prototype/E1b/0/500/fixed_0.30|fit|26|84.0549|91.3368|
|prototype/E1b/0/500/fixed_0.30|fit|28|82.5347|90.4318|
|prototype/E1b/0/500/fixed_0.30|fit|29|79.1672|88.3724|
|prototype/E1b/0/500/fixed_0.30|heldout|2|83.9094|91.2508|
|prototype/E1b/0/500/fixed_0.30|heldout|18|83.7025|91.1283|
|prototype/E1b/0/500/fixed_0.30|heldout|23|80.4245|89.1503|
|prototype/E1b/0/500/fixed_0.30|heldout|27|82.3666|90.3308|
|N2/E1b/0/500/selected|fit|1|87.0189|93.0589|
|N2/E1b/0/500/selected|fit|10|85.2103|92.0146|
|N2/E1b/0/500/selected|fit|14|82.6720|90.5142|
|N2/E1b/0/500/selected|fit|16|84.8634|91.8120|
|N2/E1b/0/500/selected|fit|19|83.5292|91.0255|
|N2/E1b/0/500/selected|fit|21|88.9721|94.1643|
|N2/E1b/0/500/selected|fit|22|86.4070|92.7079|
|N2/E1b/0/500/selected|fit|24|82.4171|90.3612|
|N2/E1b/0/500/selected|fit|25|83.5358|91.0294|
|N2/E1b/0/500/selected|fit|26|84.6107|91.6639|
|N2/E1b/0/500/selected|fit|28|84.4903|91.5932|
|N2/E1b/0/500/selected|fit|29|82.9158|90.6601|
|N2/E1b/0/500/selected|heldout|2|86.4080|92.7085|
|N2/E1b/0/500/selected|heldout|18|84.3095|91.4869|
|N2/E1b/0/500/selected|heldout|23|83.8926|91.2409|
|N2/E1b/0/500/selected|heldout|27|85.2243|92.0228|
|N2/E1b/0/500/fixed_0.30|fit|1|86.7050|92.8791|
|N2/E1b/0/500/fixed_0.30|fit|10|84.2530|91.4536|
|N2/E1b/0/500/fixed_0.30|fit|14|81.1467|89.5922|
|N2/E1b/0/500/fixed_0.30|fit|16|85.2810|92.0558|
|N2/E1b/0/500/fixed_0.30|fit|19|81.9830|90.0996|
|N2/E1b/0/500/fixed_0.30|fit|21|89.5228|94.4718|
|N2/E1b/0/500/fixed_0.30|fit|22|86.6423|92.8431|
|N2/E1b/0/500/fixed_0.30|fit|24|81.8288|90.0064|
|N2/E1b/0/500/fixed_0.30|fit|25|80.3745|89.1196|
|N2/E1b/0/500/fixed_0.30|fit|26|84.0690|91.3451|
|N2/E1b/0/500/fixed_0.30|fit|28|83.3906|90.9431|
|N2/E1b/0/500/fixed_0.30|fit|29|83.5898|91.0615|
|N2/E1b/0/500/fixed_0.30|heldout|2|86.9872|93.0408|
|N2/E1b/0/500/fixed_0.30|heldout|18|83.0679|90.7509|
|N2/E1b/0/500/fixed_0.30|heldout|23|84.5053|91.6020|
|N2/E1b/0/500/fixed_0.30|heldout|27|85.4734|92.1678|
|N3/E1b/0/500/selected|fit|1|87.0189|93.0589|
|N3/E1b/0/500/selected|fit|10|85.2103|92.0146|
|N3/E1b/0/500/selected|fit|14|82.6720|90.5142|
|N3/E1b/0/500/selected|fit|16|84.8634|91.8120|
|N3/E1b/0/500/selected|fit|19|83.5292|91.0255|
|N3/E1b/0/500/selected|fit|21|88.9721|94.1643|
|N3/E1b/0/500/selected|fit|22|86.4070|92.7079|
|N3/E1b/0/500/selected|fit|24|82.4171|90.3612|
|N3/E1b/0/500/selected|fit|25|83.5358|91.0294|
|N3/E1b/0/500/selected|fit|26|84.6107|91.6639|
|N3/E1b/0/500/selected|fit|28|84.4903|91.5932|
|N3/E1b/0/500/selected|fit|29|82.9158|90.6601|
|N3/E1b/0/500/selected|heldout|2|86.4080|92.7085|
|N3/E1b/0/500/selected|heldout|18|84.3095|91.4869|
|N3/E1b/0/500/selected|heldout|23|83.8926|91.2409|
|N3/E1b/0/500/selected|heldout|27|85.2243|92.0228|
|N3/E1b/0/500/fixed_0.30|fit|1|86.7050|92.8791|
|N3/E1b/0/500/fixed_0.30|fit|10|84.2530|91.4536|
|N3/E1b/0/500/fixed_0.30|fit|14|81.1467|89.5922|
|N3/E1b/0/500/fixed_0.30|fit|16|85.2810|92.0558|
|N3/E1b/0/500/fixed_0.30|fit|19|81.9830|90.0996|
|N3/E1b/0/500/fixed_0.30|fit|21|89.5228|94.4718|
|N3/E1b/0/500/fixed_0.30|fit|22|86.6423|92.8431|
|N3/E1b/0/500/fixed_0.30|fit|24|81.8288|90.0064|
|N3/E1b/0/500/fixed_0.30|fit|25|80.3745|89.1196|
|N3/E1b/0/500/fixed_0.30|fit|26|84.0690|91.3451|
|N3/E1b/0/500/fixed_0.30|fit|28|83.3906|90.9431|
|N3/E1b/0/500/fixed_0.30|fit|29|83.5898|91.0615|
|N3/E1b/0/500/fixed_0.30|heldout|2|86.9872|93.0408|
|N3/E1b/0/500/fixed_0.30|heldout|18|83.0679|90.7509|
|N3/E1b/0/500/fixed_0.30|heldout|23|84.5053|91.6020|
|N3/E1b/0/500/fixed_0.30|heldout|27|85.4734|92.1678|
|prototype/E1b/1/0/selected|fit|1|75.4846|86.0299|
|prototype/E1b/1/0/selected|fit|10|72.1167|83.7997|
|prototype/E1b/1/0/selected|fit|14|66.5412|79.9096|
|prototype/E1b/1/0/selected|fit|16|74.9041|85.6516|
|prototype/E1b/1/0/selected|fit|19|69.2058|81.8008|
|prototype/E1b/1/0/selected|fit|21|75.8452|86.2636|
|prototype/E1b/1/0/selected|fit|22|75.6102|86.1114|
|prototype/E1b/1/0/selected|fit|24|70.8430|82.9335|
|prototype/E1b/1/0/selected|fit|25|71.3207|83.2598|
|prototype/E1b/1/0/selected|fit|26|72.2598|83.8963|
|prototype/E1b/1/0/selected|fit|28|69.6784|82.1300|
|prototype/E1b/1/0/selected|fit|29|73.3807|84.6469|
|prototype/E1b/1/0/selected|heldout|2|77.1710|87.1147|
|prototype/E1b/1/0/selected|heldout|18|70.1952|82.4879|
|prototype/E1b/1/0/selected|heldout|23|76.7140|86.8228|
|prototype/E1b/1/0/selected|heldout|27|73.6153|84.8028|
|prototype/E1b/1/0/fixed_0.30|fit|1|84.8491|91.8036|
|prototype/E1b/1/0/fixed_0.30|fit|10|81.3840|89.7367|
|prototype/E1b/1/0/fixed_0.30|fit|14|77.0066|87.0099|
|prototype/E1b/1/0/fixed_0.30|fit|16|83.3540|90.9214|
|prototype/E1b/1/0/fixed_0.30|fit|19|79.1068|88.3348|
|prototype/E1b/1/0/fixed_0.30|fit|21|85.0031|91.8937|
|prototype/E1b/1/0/fixed_0.30|fit|22|84.1953|91.4196|
|prototype/E1b/1/0/fixed_0.30|fit|24|80.2626|89.0508|
|prototype/E1b/1/0/fixed_0.30|fit|25|80.7222|89.3329|
|prototype/E1b/1/0/fixed_0.30|fit|26|81.6425|89.8936|
|prototype/E1b/1/0/fixed_0.30|fit|28|79.5083|88.5846|
|prototype/E1b/1/0/fixed_0.30|fit|29|81.9740|90.0942|
|prototype/E1b/1/0/fixed_0.30|heldout|2|85.9767|92.4597|
|prototype/E1b/1/0/fixed_0.30|heldout|18|79.5561|88.6142|
|prototype/E1b/1/0/fixed_0.30|heldout|23|84.3870|91.5325|
|prototype/E1b/1/0/fixed_0.30|heldout|27|81.8786|90.0366|
|N2/E1b/1/0/selected|fit|1|88.4540|93.8733|
|N2/E1b/1/0/selected|fit|10|86.5498|92.7900|
|N2/E1b/1/0/selected|fit|14|83.9899|91.2984|
|N2/E1b/1/0/selected|fit|16|83.7875|91.1786|
|N2/E1b/1/0/selected|fit|19|86.0570|92.5060|
|N2/E1b/1/0/selected|fit|21|85.8910|92.4101|
|N2/E1b/1/0/selected|fit|22|86.9244|93.0049|
|N2/E1b/1/0/selected|fit|24|83.9105|91.2514|
|N2/E1b/1/0/selected|fit|25|85.3235|92.0806|
|N2/E1b/1/0/selected|fit|26|86.1009|92.5314|
|N2/E1b/1/0/selected|fit|28|84.5775|91.6444|
|N2/E1b/1/0/selected|fit|29|82.2074|90.2350|
|N2/E1b/1/0/selected|heldout|2|87.8044|93.5062|
|N2/E1b/1/0/selected|heldout|18|85.3778|92.1122|
|N2/E1b/1/0/selected|heldout|23|83.7241|91.1411|
|N2/E1b/1/0/selected|heldout|27|83.8436|91.2119|
|N2/E1b/1/0/fixed_0.30|fit|1|88.7381|94.0331|
|N2/E1b/1/0/fixed_0.30|fit|10|86.2884|92.6396|
|N2/E1b/1/0/fixed_0.30|fit|14|83.5085|91.0132|
|N2/E1b/1/0/fixed_0.30|fit|16|85.0879|91.9432|
|N2/E1b/1/0/fixed_0.30|fit|19|84.8852|91.8247|
|N2/E1b/1/0/fixed_0.30|fit|21|88.6870|94.0044|
|N2/E1b/1/0/fixed_0.30|fit|22|87.6147|93.3985|
|N2/E1b/1/0/fixed_0.30|fit|24|83.9372|91.2672|
|N2/E1b/1/0/fixed_0.30|fit|25|84.8144|91.7833|
|N2/E1b/1/0/fixed_0.30|fit|26|86.4820|92.7510|
|N2/E1b/1/0/fixed_0.30|fit|28|83.7025|91.1283|
|N2/E1b/1/0/fixed_0.30|fit|29|83.7779|91.1730|
|N2/E1b/1/0/fixed_0.30|heldout|2|88.5673|93.9371|
|N2/E1b/1/0/fixed_0.30|heldout|18|84.1910|91.4171|
|N2/E1b/1/0/fixed_0.30|heldout|23|85.2833|92.0572|
|N2/E1b/1/0/fixed_0.30|heldout|27|84.8169|91.7848|
|N3/E1b/1/0/selected|fit|1|88.4540|93.8733|
|N3/E1b/1/0/selected|fit|10|86.5498|92.7900|
|N3/E1b/1/0/selected|fit|14|83.9899|91.2984|
|N3/E1b/1/0/selected|fit|16|83.7875|91.1786|
|N3/E1b/1/0/selected|fit|19|86.0570|92.5060|
|N3/E1b/1/0/selected|fit|21|85.8910|92.4101|
|N3/E1b/1/0/selected|fit|22|86.9244|93.0049|
|N3/E1b/1/0/selected|fit|24|83.9105|91.2514|
|N3/E1b/1/0/selected|fit|25|85.3235|92.0806|
|N3/E1b/1/0/selected|fit|26|86.1009|92.5314|
|N3/E1b/1/0/selected|fit|28|84.5775|91.6444|
|N3/E1b/1/0/selected|fit|29|82.2074|90.2350|
|N3/E1b/1/0/selected|heldout|2|87.8044|93.5062|
|N3/E1b/1/0/selected|heldout|18|85.3778|92.1122|
|N3/E1b/1/0/selected|heldout|23|83.7241|91.1411|
|N3/E1b/1/0/selected|heldout|27|83.8436|91.2119|
|N3/E1b/1/0/fixed_0.30|fit|1|88.7381|94.0331|
|N3/E1b/1/0/fixed_0.30|fit|10|86.2884|92.6396|
|N3/E1b/1/0/fixed_0.30|fit|14|83.5085|91.0132|
|N3/E1b/1/0/fixed_0.30|fit|16|85.0879|91.9432|
|N3/E1b/1/0/fixed_0.30|fit|19|84.8852|91.8247|
|N3/E1b/1/0/fixed_0.30|fit|21|88.6870|94.0044|
|N3/E1b/1/0/fixed_0.30|fit|22|87.6147|93.3985|
|N3/E1b/1/0/fixed_0.30|fit|24|83.9372|91.2672|
|N3/E1b/1/0/fixed_0.30|fit|25|84.8144|91.7833|
|N3/E1b/1/0/fixed_0.30|fit|26|86.4820|92.7510|
|N3/E1b/1/0/fixed_0.30|fit|28|83.7025|91.1283|
|N3/E1b/1/0/fixed_0.30|fit|29|83.7779|91.1730|
|N3/E1b/1/0/fixed_0.30|heldout|2|88.5673|93.9371|
|N3/E1b/1/0/fixed_0.30|heldout|18|84.1910|91.4171|
|N3/E1b/1/0/fixed_0.30|heldout|23|85.2833|92.0572|
|N3/E1b/1/0/fixed_0.30|heldout|27|84.8169|91.7848|
|prototype/E1b/1/300/selected|fit|1|87.7372|93.4681|
|prototype/E1b/1/300/selected|fit|10|86.4547|92.7354|
|prototype/E1b/1/300/selected|fit|14|81.7688|89.9701|
|prototype/E1b/1/300/selected|fit|16|84.4179|91.5506|
|prototype/E1b/1/300/selected|fit|19|84.0959|91.3610|
|prototype/E1b/1/300/selected|fit|21|87.5042|93.3357|
|prototype/E1b/1/300/selected|fit|22|87.1346|93.1250|
|prototype/E1b/1/300/selected|fit|24|82.3752|90.3359|
|prototype/E1b/1/300/selected|fit|25|85.7062|92.3030|
|prototype/E1b/1/300/selected|fit|26|85.7336|92.3189|
|prototype/E1b/1/300/selected|fit|28|83.2157|90.8390|
|prototype/E1b/1/300/selected|fit|29|82.3823|90.3402|
|prototype/E1b/1/300/selected|heldout|2|87.6448|93.4156|
|prototype/E1b/1/300/selected|heldout|18|84.7145|91.7248|
|prototype/E1b/1/300/selected|heldout|23|84.2050|91.4253|
|prototype/E1b/1/300/selected|heldout|27|84.0725|91.3472|
|prototype/E1b/1/300/fixed_0.30|fit|1|86.9020|92.9920|
|prototype/E1b/1/300/fixed_0.30|fit|10|86.0522|92.5033|
|prototype/E1b/1/300/fixed_0.30|fit|14|82.2310|90.2492|
|prototype/E1b/1/300/fixed_0.30|fit|16|82.6257|90.4864|
|prototype/E1b/1/300/fixed_0.30|fit|19|84.5230|91.6124|
|prototype/E1b/1/300/fixed_0.30|fit|21|86.1611|92.5662|
|prototype/E1b/1/300/fixed_0.30|fit|22|85.6134|92.2492|
|prototype/E1b/1/300/fixed_0.30|fit|24|81.8048|89.9919|
|prototype/E1b/1/300/fixed_0.30|fit|25|86.4798|92.7498|
|prototype/E1b/1/300/fixed_0.30|fit|26|85.4149|92.1338|
|prototype/E1b/1/300/fixed_0.30|fit|28|83.0259|90.7259|
|prototype/E1b/1/300/fixed_0.30|fit|29|80.4208|89.1480|
|prototype/E1b/1/300/fixed_0.30|heldout|2|86.2623|92.6246|
|prototype/E1b/1/300/fixed_0.30|heldout|18|85.2401|92.0320|
|prototype/E1b/1/300/fixed_0.30|heldout|23|82.0659|90.1496|
|prototype/E1b/1/300/fixed_0.30|heldout|27|83.2681|90.8703|
|N2/E1b/1/300/selected|fit|1|88.4949|93.8963|
|N2/E1b/1/300/selected|fit|10|85.9267|92.4307|
|N2/E1b/1/300/selected|fit|14|83.0013|90.7111|
|N2/E1b/1/300/selected|fit|16|86.3704|92.6868|
|N2/E1b/1/300/selected|fit|19|85.4737|92.1680|
|N2/E1b/1/300/selected|fit|21|89.9785|94.7249|
|N2/E1b/1/300/selected|fit|22|86.9882|93.0414|
|N2/E1b/1/300/selected|fit|24|83.6109|91.0740|
|N2/E1b/1/300/selected|fit|25|84.8802|91.8218|
|N2/E1b/1/300/selected|fit|26|85.8986|92.4145|
|N2/E1b/1/300/selected|fit|28|84.6235|91.6714|
|N2/E1b/1/300/selected|fit|29|83.0606|90.7465|
|N2/E1b/1/300/selected|heldout|2|87.9579|93.5932|
|N2/E1b/1/300/selected|heldout|18|85.3596|92.1016|
|N2/E1b/1/300/selected|heldout|23|85.7120|92.3064|
|N2/E1b/1/300/selected|heldout|27|85.8789|92.4031|
|N2/E1b/1/300/fixed_0.30|fit|1|88.0561|93.6488|
|N2/E1b/1/300/fixed_0.30|fit|10|84.8491|91.8036|
|N2/E1b/1/300/fixed_0.30|fit|14|81.6701|89.9104|
|N2/E1b/1/300/fixed_0.30|fit|16|86.4741|92.7465|
|N2/E1b/1/300/fixed_0.30|fit|19|83.7053|91.1300|
|N2/E1b/1/300/fixed_0.30|fit|21|89.9647|94.7173|
|N2/E1b/1/300/fixed_0.30|fit|22|86.7656|92.9139|
|N2/E1b/1/300/fixed_0.30|fit|24|82.9541|90.6830|
|N2/E1b/1/300/fixed_0.30|fit|25|83.7264|91.1425|
|N2/E1b/1/300/fixed_0.30|fit|26|85.0706|91.9331|
|N2/E1b/1/300/fixed_0.30|fit|28|83.3169|90.8993|
|N2/E1b/1/300/fixed_0.30|fit|29|83.7361|91.1483|
|N2/E1b/1/300/fixed_0.30|heldout|2|87.9282|93.5764|
|N2/E1b/1/300/fixed_0.30|heldout|18|83.9664|91.2845|
|N2/E1b/1/300/fixed_0.30|heldout|23|85.9172|92.4252|
|N2/E1b/1/300/fixed_0.30|heldout|27|85.8414|92.3813|
|N3/E1b/1/300/selected|fit|1|88.4949|93.8963|
|N3/E1b/1/300/selected|fit|10|85.9267|92.4307|
|N3/E1b/1/300/selected|fit|14|83.0013|90.7111|
|N3/E1b/1/300/selected|fit|16|86.3704|92.6868|
|N3/E1b/1/300/selected|fit|19|85.4737|92.1680|
|N3/E1b/1/300/selected|fit|21|89.9785|94.7249|
|N3/E1b/1/300/selected|fit|22|86.9882|93.0414|
|N3/E1b/1/300/selected|fit|24|83.6109|91.0740|
|N3/E1b/1/300/selected|fit|25|84.8802|91.8218|
|N3/E1b/1/300/selected|fit|26|85.8986|92.4145|
|N3/E1b/1/300/selected|fit|28|84.6235|91.6714|
|N3/E1b/1/300/selected|fit|29|83.0606|90.7465|
|N3/E1b/1/300/selected|heldout|2|87.9579|93.5932|
|N3/E1b/1/300/selected|heldout|18|85.3596|92.1016|
|N3/E1b/1/300/selected|heldout|23|85.7120|92.3064|
|N3/E1b/1/300/selected|heldout|27|85.8789|92.4031|
|N3/E1b/1/300/fixed_0.30|fit|1|88.0561|93.6488|
|N3/E1b/1/300/fixed_0.30|fit|10|84.8491|91.8036|
|N3/E1b/1/300/fixed_0.30|fit|14|81.6701|89.9104|
|N3/E1b/1/300/fixed_0.30|fit|16|86.4741|92.7465|
|N3/E1b/1/300/fixed_0.30|fit|19|83.7053|91.1300|
|N3/E1b/1/300/fixed_0.30|fit|21|89.9647|94.7173|
|N3/E1b/1/300/fixed_0.30|fit|22|86.7656|92.9139|
|N3/E1b/1/300/fixed_0.30|fit|24|82.9541|90.6830|
|N3/E1b/1/300/fixed_0.30|fit|25|83.7264|91.1425|
|N3/E1b/1/300/fixed_0.30|fit|26|85.0706|91.9331|
|N3/E1b/1/300/fixed_0.30|fit|28|83.3169|90.8993|
|N3/E1b/1/300/fixed_0.30|fit|29|83.7361|91.1483|
|N3/E1b/1/300/fixed_0.30|heldout|2|87.9282|93.5764|
|N3/E1b/1/300/fixed_0.30|heldout|18|83.9664|91.2845|
|N3/E1b/1/300/fixed_0.30|heldout|23|85.9172|92.4252|
|N3/E1b/1/300/fixed_0.30|heldout|27|85.8414|92.3813|
|prototype/E1b/1/500/selected|fit|1|88.1994|93.7297|
|prototype/E1b/1/500/selected|fit|10|86.8429|92.9582|
|prototype/E1b/1/500/selected|fit|14|82.2740|90.2751|
|prototype/E1b/1/500/selected|fit|16|84.1427|91.3886|
|prototype/E1b/1/500/selected|fit|19|84.9208|91.8456|
|prototype/E1b/1/500/selected|fit|21|87.9785|93.6048|
|prototype/E1b/1/500/selected|fit|22|87.4777|93.3207|
|prototype/E1b/1/500/selected|fit|24|82.8580|90.6255|
|prototype/E1b/1/500/selected|fit|25|85.2985|92.0660|
|prototype/E1b/1/500/selected|fit|26|85.8159|92.3666|
|prototype/E1b/1/500/selected|fit|28|84.1663|91.4025|
|prototype/E1b/1/500/selected|fit|29|82.1269|90.1865|
|prototype/E1b/1/500/selected|heldout|2|87.9660|93.5978|
|prototype/E1b/1/500/selected|heldout|18|85.3128|92.0744|
|prototype/E1b/1/500/selected|heldout|23|84.1959|91.4199|
|prototype/E1b/1/500/selected|heldout|27|84.5236|91.6128|
|prototype/E1b/1/500/fixed_0.30|fit|1|86.8208|92.9455|
|prototype/E1b/1/500/fixed_0.30|fit|10|85.9683|92.4548|
|prototype/E1b/1/500/fixed_0.30|fit|14|81.9877|90.1025|
|prototype/E1b/1/500/fixed_0.30|fit|16|81.6146|89.8767|
|prototype/E1b/1/500/fixed_0.30|fit|19|84.6697|91.6986|
|prototype/E1b/1/500/fixed_0.30|fit|21|86.1894|92.5825|
|prototype/E1b/1/500/fixed_0.30|fit|22|85.0348|91.9122|
|prototype/E1b/1/500/fixed_0.30|fit|24|81.8003|89.9892|
|prototype/E1b/1/500/fixed_0.30|fit|25|86.1972|92.5870|
|prototype/E1b/1/500/fixed_0.30|fit|26|84.8757|91.8192|
|prototype/E1b/1/500/fixed_0.30|fit|28|83.1295|90.7877|
|prototype/E1b/1/500/fixed_0.30|fit|29|79.6962|88.7011|
|prototype/E1b/1/500/fixed_0.30|heldout|2|85.6283|92.2578|
|prototype/E1b/1/500/fixed_0.30|heldout|18|85.0959|91.9479|
|prototype/E1b/1/500/fixed_0.30|heldout|23|81.5311|89.8260|
|prototype/E1b/1/500/fixed_0.30|heldout|27|83.0777|90.7567|
|N2/E1b/1/500/selected|fit|1|87.8980|93.5593|
|N2/E1b/1/500/selected|fit|10|84.9839|91.8825|
|N2/E1b/1/500/selected|fit|14|82.5254|90.4262|
|N2/E1b/1/500/selected|fit|16|86.1661|92.5690|
|N2/E1b/1/500/selected|fit|19|84.8484|91.8033|
|N2/E1b/1/500/selected|fit|21|89.7147|94.5785|
|N2/E1b/1/500/selected|fit|22|86.2975|92.6448|
|N2/E1b/1/500/selected|fit|24|83.2224|90.8430|
|N2/E1b/1/500/selected|fit|25|83.6913|91.1217|
|N2/E1b/1/500/selected|fit|26|85.0483|91.9201|
|N2/E1b/1/500/selected|fit|28|83.9088|91.2504|
|N2/E1b/1/500/selected|fit|29|83.3396|90.9128|
|N2/E1b/1/500/selected|heldout|2|87.4381|93.2981|
|N2/E1b/1/500/selected|heldout|18|84.4342|91.5602|
|N2/E1b/1/500/selected|heldout|23|85.3084|92.0718|
|N2/E1b/1/500/selected|heldout|27|85.6580|92.2750|
|N2/E1b/1/500/fixed_0.30|fit|1|87.1983|93.1614|
|N2/E1b/1/500/fixed_0.30|fit|10|83.5930|91.0634|
|N2/E1b/1/500/fixed_0.30|fit|14|80.9540|89.4747|
|N2/E1b/1/500/fixed_0.30|fit|16|85.9953|92.4704|
|N2/E1b/1/500/fixed_0.30|fit|19|82.9646|90.6893|
|N2/E1b/1/500/fixed_0.30|fit|21|89.6993|94.5700|
|N2/E1b/1/500/fixed_0.30|fit|22|85.9198|92.4267|
|N2/E1b/1/500/fixed_0.30|fit|24|82.3853|90.3420|
|N2/E1b/1/500/fixed_0.30|fit|25|81.1215|89.5769|
|N2/E1b/1/500/fixed_0.30|fit|26|84.0246|91.3189|
|N2/E1b/1/500/fixed_0.30|fit|28|82.3969|90.3490|
|N2/E1b/1/500/fixed_0.30|fit|29|83.7445|91.1532|
|N2/E1b/1/500/fixed_0.30|heldout|2|87.1485|93.1330|
|N2/E1b/1/500/fixed_0.30|heldout|18|82.8347|90.6116|
|N2/E1b/1/500/fixed_0.30|heldout|23|85.4543|92.1567|
|N2/E1b/1/500/fixed_0.30|heldout|27|85.4983|92.1823|
|N3/E1b/1/500/selected|fit|1|87.8980|93.5593|
|N3/E1b/1/500/selected|fit|10|84.9839|91.8825|
|N3/E1b/1/500/selected|fit|14|82.5254|90.4262|
|N3/E1b/1/500/selected|fit|16|86.1661|92.5690|
|N3/E1b/1/500/selected|fit|19|84.8484|91.8033|
|N3/E1b/1/500/selected|fit|21|89.7147|94.5785|
|N3/E1b/1/500/selected|fit|22|86.2975|92.6448|
|N3/E1b/1/500/selected|fit|24|83.2224|90.8430|
|N3/E1b/1/500/selected|fit|25|83.6913|91.1217|
|N3/E1b/1/500/selected|fit|26|85.0483|91.9201|
|N3/E1b/1/500/selected|fit|28|83.9088|91.2504|
|N3/E1b/1/500/selected|fit|29|83.3396|90.9128|
|N3/E1b/1/500/selected|heldout|2|87.4381|93.2981|
|N3/E1b/1/500/selected|heldout|18|84.4342|91.5602|
|N3/E1b/1/500/selected|heldout|23|85.3084|92.0718|
|N3/E1b/1/500/selected|heldout|27|85.6580|92.2750|
|N3/E1b/1/500/fixed_0.30|fit|1|87.1983|93.1614|
|N3/E1b/1/500/fixed_0.30|fit|10|83.5930|91.0634|
|N3/E1b/1/500/fixed_0.30|fit|14|80.9540|89.4747|
|N3/E1b/1/500/fixed_0.30|fit|16|85.9953|92.4704|
|N3/E1b/1/500/fixed_0.30|fit|19|82.9646|90.6893|
|N3/E1b/1/500/fixed_0.30|fit|21|89.6993|94.5700|
|N3/E1b/1/500/fixed_0.30|fit|22|85.9198|92.4267|
|N3/E1b/1/500/fixed_0.30|fit|24|82.3853|90.3420|
|N3/E1b/1/500/fixed_0.30|fit|25|81.1215|89.5769|
|N3/E1b/1/500/fixed_0.30|fit|26|84.0246|91.3189|
|N3/E1b/1/500/fixed_0.30|fit|28|82.3969|90.3490|
|N3/E1b/1/500/fixed_0.30|fit|29|83.7445|91.1532|
|N3/E1b/1/500/fixed_0.30|heldout|2|87.1485|93.1330|
|N3/E1b/1/500/fixed_0.30|heldout|18|82.8347|90.6116|
|N3/E1b/1/500/fixed_0.30|heldout|23|85.4543|92.1567|
|N3/E1b/1/500/fixed_0.30|heldout|27|85.4983|92.1823|

## Liver-area tertiles
Fit12 slice-area cutoffs at224: [2216.333333333333, 5349.666666666666]. Fixed before heldout labels; same cutoffs applied to heldout. Patient-stratum pooled metrics and counts below.

|Readout/model/seed/batch/point|Scope|Stratum|IoU|Dice|Slices|Patients|
|---|---|---|---:|---:|---:|---:|
|prototype/E0/0/0/selected|fit|tiny|62.025103699412455|75.28592832596759|440|12|
|prototype/E0/0/0/selected|fit|medium|85.34803679275244|92.07819732649664|440|12|
|prototype/E0/0/0/selected|fit|large|90.69328473917666|95.11017154357688|440|12|
|prototype/E0/0/0/selected|heldout|tiny|67.23221911329088|80.16282126088579|204|4|
|prototype/E0/0/0/selected|heldout|medium|84.67237652306106|91.62839614894459|168|4|
|prototype/E0/0/0/selected|heldout|large|90.81857470713999|95.18188996247045|177|4|
|prototype/E0/0/0/fixed_0.30|fit|tiny|51.212670701341374|66.41845503377111|440|12|
|prototype/E0/0/0/fixed_0.30|fit|medium|79.44210709663791|88.49382716383411|440|12|
|prototype/E0/0/0/fixed_0.30|fit|large|87.53249634797417|93.33468878983108|440|12|
|prototype/E0/0/0/fixed_0.30|heldout|tiny|56.70118845556163|72.06923364999824|204|4|
|prototype/E0/0/0/fixed_0.30|heldout|medium|81.25939148743971|89.5422221874469|168|4|
|prototype/E0/0/0/fixed_0.30|heldout|large|89.13413651729758|94.21732283697943|177|4|
|N2/E0/0/0/selected|fit|tiny|62.2853568407888|74.92155810405426|440|12|
|N2/E0/0/0/selected|fit|medium|83.90900502790463|91.22710062645884|440|12|
|N2/E0/0/0/selected|fit|large|89.82825799337434|94.63080699599509|440|12|
|N2/E0/0/0/selected|heldout|tiny|68.63587768119658|81.28229212093976|204|4|
|N2/E0/0/0/selected|heldout|medium|82.4142773872592|90.2682878519132|168|4|
|N2/E0/0/0/selected|heldout|large|89.88783718297267|94.66986138067614|177|4|
|N2/E0/0/0/fixed_0.30|fit|tiny|62.2853568407888|74.92155810405426|440|12|
|N2/E0/0/0/fixed_0.30|fit|medium|83.90900502790463|91.22710062645884|440|12|
|N2/E0/0/0/fixed_0.30|fit|large|89.82825799337434|94.63080699599509|440|12|
|N2/E0/0/0/fixed_0.30|heldout|tiny|68.63587768119658|81.28229212093976|204|4|
|N2/E0/0/0/fixed_0.30|heldout|medium|82.4142773872592|90.2682878519132|168|4|
|N2/E0/0/0/fixed_0.30|heldout|large|89.88783718297267|94.66986138067614|177|4|
|N3/E0/0/0/selected|fit|tiny|62.2853568407888|74.92155810405426|440|12|
|N3/E0/0/0/selected|fit|medium|83.90900502790463|91.22710062645884|440|12|
|N3/E0/0/0/selected|fit|large|89.82825799337434|94.63080699599509|440|12|
|N3/E0/0/0/selected|heldout|tiny|68.63587768119658|81.28229212093976|204|4|
|N3/E0/0/0/selected|heldout|medium|82.4142773872592|90.2682878519132|168|4|
|N3/E0/0/0/selected|heldout|large|89.88783718297267|94.66986138067614|177|4|
|N3/E0/0/0/fixed_0.30|fit|tiny|62.2853568407888|74.92155810405426|440|12|
|N3/E0/0/0/fixed_0.30|fit|medium|83.90900502790463|91.22710062645884|440|12|
|N3/E0/0/0/fixed_0.30|fit|large|89.82825799337434|94.63080699599509|440|12|
|N3/E0/0/0/fixed_0.30|heldout|tiny|68.63587768119658|81.28229212093976|204|4|
|N3/E0/0/0/fixed_0.30|heldout|medium|82.4142773872592|90.2682878519132|168|4|
|N3/E0/0/0/fixed_0.30|heldout|large|89.88783718297267|94.66986138067614|177|4|
|prototype/E0/1/0/selected|fit|tiny|62.025103699412455|75.28592832596759|440|12|
|prototype/E0/1/0/selected|fit|medium|85.34803679275244|92.07819732649664|440|12|
|prototype/E0/1/0/selected|fit|large|90.69328473917666|95.11017154357688|440|12|
|prototype/E0/1/0/selected|heldout|tiny|67.23221911329088|80.16282126088579|204|4|
|prototype/E0/1/0/selected|heldout|medium|84.67237652306106|91.62839614894459|168|4|
|prototype/E0/1/0/selected|heldout|large|90.81857470713999|95.18188996247045|177|4|
|prototype/E0/1/0/fixed_0.30|fit|tiny|51.212670701341374|66.41845503377111|440|12|
|prototype/E0/1/0/fixed_0.30|fit|medium|79.44210709663791|88.49382716383411|440|12|
|prototype/E0/1/0/fixed_0.30|fit|large|87.53249634797417|93.33468878983108|440|12|
|prototype/E0/1/0/fixed_0.30|heldout|tiny|56.70118845556163|72.06923364999824|204|4|
|prototype/E0/1/0/fixed_0.30|heldout|medium|81.25939148743971|89.5422221874469|168|4|
|prototype/E0/1/0/fixed_0.30|heldout|large|89.13413651729758|94.21732283697943|177|4|
|N2/E0/1/0/selected|fit|tiny|61.297742119863294|74.18662158370852|440|12|
|N2/E0/1/0/selected|fit|medium|83.95563298751763|91.25295830085388|440|12|
|N2/E0/1/0/selected|fit|large|90.05321810816663|94.75537565794782|440|12|
|N2/E0/1/0/selected|heldout|tiny|67.88960578850504|80.74808155987903|204|4|
|N2/E0/1/0/selected|heldout|medium|82.60235463586031|90.37454636148361|168|4|
|N2/E0/1/0/selected|heldout|large|90.17539813828688|94.82842252910056|177|4|
|N2/E0/1/0/fixed_0.30|fit|tiny|61.297742119863294|74.18662158370852|440|12|
|N2/E0/1/0/fixed_0.30|fit|medium|83.95563298751763|91.25295830085388|440|12|
|N2/E0/1/0/fixed_0.30|fit|large|90.05321810816663|94.75537565794782|440|12|
|N2/E0/1/0/fixed_0.30|heldout|tiny|67.88960578850504|80.74808155987903|204|4|
|N2/E0/1/0/fixed_0.30|heldout|medium|82.60235463586031|90.37454636148361|168|4|
|N2/E0/1/0/fixed_0.30|heldout|large|90.17539813828688|94.82842252910056|177|4|
|N3/E0/1/0/selected|fit|tiny|61.297742119863294|74.18662158370852|440|12|
|N3/E0/1/0/selected|fit|medium|83.95563298751763|91.25295830085388|440|12|
|N3/E0/1/0/selected|fit|large|90.05321810816663|94.75537565794782|440|12|
|N3/E0/1/0/selected|heldout|tiny|67.88960578850504|80.74808155987903|204|4|
|N3/E0/1/0/selected|heldout|medium|82.60235463586031|90.37454636148361|168|4|
|N3/E0/1/0/selected|heldout|large|90.17539813828688|94.82842252910056|177|4|
|N3/E0/1/0/fixed_0.30|fit|tiny|61.297742119863294|74.18662158370852|440|12|
|N3/E0/1/0/fixed_0.30|fit|medium|83.95563298751763|91.25295830085388|440|12|
|N3/E0/1/0/fixed_0.30|fit|large|90.05321810816663|94.75537565794782|440|12|
|N3/E0/1/0/fixed_0.30|heldout|tiny|67.88960578850504|80.74808155987903|204|4|
|N3/E0/1/0/fixed_0.30|heldout|medium|82.60235463586031|90.37454636148361|168|4|
|N3/E0/1/0/fixed_0.30|heldout|large|90.17539813828688|94.82842252910056|177|4|
|prototype/E1b/0/0/selected|fit|tiny|37.21052726183628|52.88830227089229|440|12|
|prototype/E1b/0/0/selected|fit|medium|69.01233495527424|81.5729992817674|440|12|
|prototype/E1b/0/0/selected|fit|large|79.84867927401652|88.7568521342128|440|12|
|prototype/E1b/0/0/selected|heldout|tiny|42.380269695625714|58.9865918292956|204|4|
|prototype/E1b/0/0/selected|heldout|medium|72.40287806511286|83.82625056442939|168|4|
|prototype/E1b/0/0/selected|heldout|large|82.31759048570571|90.22134764734975|177|4|
|prototype/E1b/0/0/fixed_0.30|fit|tiny|51.212670701341374|66.41845503377111|440|12|
|prototype/E1b/0/0/fixed_0.30|fit|medium|79.44210709663791|88.49382716383411|440|12|
|prototype/E1b/0/0/fixed_0.30|fit|large|87.53249634797417|93.33468878983108|440|12|
|prototype/E1b/0/0/fixed_0.30|heldout|tiny|56.70118845556163|72.06923364999824|204|4|
|prototype/E1b/0/0/fixed_0.30|heldout|medium|81.25939148743971|89.5422221874469|168|4|
|prototype/E1b/0/0/fixed_0.30|heldout|large|89.13413651729758|94.21732283697943|177|4|
|N2/E1b/0/0/selected|fit|tiny|63.6846776508112|75.81238973864234|440|12|
|N2/E1b/0/0/selected|fit|medium|83.6574345674169|91.08295204886845|440|12|
|N2/E1b/0/0/selected|fit|large|89.02464067104678|94.18069613965149|440|12|
|N2/E1b/0/0/selected|heldout|tiny|69.42071536460674|81.82856683831885|204|4|
|N2/E1b/0/0/selected|heldout|medium|81.70366184241772|89.85880575091058|168|4|
|N2/E1b/0/0/selected|heldout|large|88.81207991195406|94.06763777386821|177|4|
|N2/E1b/0/0/fixed_0.30|fit|tiny|62.2853568407888|74.92155810405426|440|12|
|N2/E1b/0/0/fixed_0.30|fit|medium|83.90900502790463|91.22710062645884|440|12|
|N2/E1b/0/0/fixed_0.30|fit|large|89.82825799337434|94.63080699599509|440|12|
|N2/E1b/0/0/fixed_0.30|heldout|tiny|68.63587768119658|81.28229212093976|204|4|
|N2/E1b/0/0/fixed_0.30|heldout|medium|82.4142773872592|90.2682878519132|168|4|
|N2/E1b/0/0/fixed_0.30|heldout|large|89.88783718297267|94.66986138067614|177|4|
|N3/E1b/0/0/selected|fit|tiny|63.6846776508112|75.81238973864234|440|12|
|N3/E1b/0/0/selected|fit|medium|83.6574345674169|91.08295204886845|440|12|
|N3/E1b/0/0/selected|fit|large|89.02464067104678|94.18069613965149|440|12|
|N3/E1b/0/0/selected|heldout|tiny|69.42071536460674|81.82856683831885|204|4|
|N3/E1b/0/0/selected|heldout|medium|81.70366184241772|89.85880575091058|168|4|
|N3/E1b/0/0/selected|heldout|large|88.81207991195406|94.06763777386821|177|4|
|N3/E1b/0/0/fixed_0.30|fit|tiny|62.2853568407888|74.92155810405426|440|12|
|N3/E1b/0/0/fixed_0.30|fit|medium|83.90900502790463|91.22710062645884|440|12|
|N3/E1b/0/0/fixed_0.30|fit|large|89.82825799337434|94.63080699599509|440|12|
|N3/E1b/0/0/fixed_0.30|heldout|tiny|68.63587768119658|81.28229212093976|204|4|
|N3/E1b/0/0/fixed_0.30|heldout|medium|82.4142773872592|90.2682878519132|168|4|
|N3/E1b/0/0/fixed_0.30|heldout|large|89.88783718297267|94.66986138067614|177|4|
|prototype/E1b/0/300/selected|fit|tiny|64.60475209400259|77.5616921336005|440|12|
|prototype/E1b/0/300/selected|fit|medium|82.69692826884078|90.4971813141159|440|12|
|prototype/E1b/0/300/selected|fit|large|89.31064692538344|94.3413559423492|440|12|
|prototype/E1b/0/300/selected|heldout|tiny|70.1609763109726|82.37477002914576|204|4|
|prototype/E1b/0/300/selected|heldout|medium|83.08038565496555|90.68125207942825|168|4|
|prototype/E1b/0/300/selected|heldout|large|89.09832855068763|94.23182072060567|177|4|
|prototype/E1b/0/300/fixed_0.30|fit|tiny|68.84506151188552|80.78586725890399|440|12|
|prototype/E1b/0/300/fixed_0.30|fit|medium|82.33093188874814|90.27944684971885|440|12|
|prototype/E1b/0/300/fixed_0.30|fit|large|88.15387921015868|93.68853742470566|440|12|
|prototype/E1b/0/300/fixed_0.30|heldout|tiny|72.85909890825513|84.24288322250257|204|4|
|prototype/E1b/0/300/fixed_0.30|heldout|medium|81.8422077777523|89.95555801928258|168|4|
|prototype/E1b/0/300/fixed_0.30|heldout|large|87.78904756869225|93.48948640726061|177|4|
|N2/E1b/0/300/selected|fit|tiny|61.27908956189046|74.1205870523306|440|12|
|N2/E1b/0/300/selected|fit|medium|83.84872366694795|91.18333183997181|440|12|
|N2/E1b/0/300/selected|fit|large|89.66913287759455|94.54133758680297|440|12|
|N2/E1b/0/300/selected|heldout|tiny|69.58693588454027|82.02217172569057|204|4|
|N2/E1b/0/300/selected|heldout|medium|84.07417265712107|91.27897204610517|168|4|
|N2/E1b/0/300/selected|heldout|large|89.45935056380863|94.43089157755558|177|4|
|N2/E1b/0/300/fixed_0.30|fit|tiny|57.18705226697705|70.86858934858732|440|12|
|N2/E1b/0/300/fixed_0.30|fit|medium|82.8080441490802|90.54175387477521|440|12|
|N2/E1b/0/300/fixed_0.30|fit|large|89.93510357863431|94.68883375055988|440|12|
|N2/E1b/0/300/fixed_0.30|heldout|tiny|65.74695794080482|79.25681321288533|204|4|
|N2/E1b/0/300/fixed_0.30|heldout|medium|84.02024920924299|91.2249714479258|168|4|
|N2/E1b/0/300/fixed_0.30|heldout|large|90.12629562384897|94.80023411626078|177|4|
|N3/E1b/0/300/selected|fit|tiny|61.27908956189046|74.1205870523306|440|12|
|N3/E1b/0/300/selected|fit|medium|83.84872366694795|91.18333183997181|440|12|
|N3/E1b/0/300/selected|fit|large|89.66913287759455|94.54133758680297|440|12|
|N3/E1b/0/300/selected|heldout|tiny|69.58693588454027|82.02217172569057|204|4|
|N3/E1b/0/300/selected|heldout|medium|84.07417265712107|91.27897204610517|168|4|
|N3/E1b/0/300/selected|heldout|large|89.45935056380863|94.43089157755558|177|4|
|N3/E1b/0/300/fixed_0.30|fit|tiny|57.18705226697705|70.86858934858732|440|12|
|N3/E1b/0/300/fixed_0.30|fit|medium|82.8080441490802|90.54175387477521|440|12|
|N3/E1b/0/300/fixed_0.30|fit|large|89.93510357863431|94.68883375055988|440|12|
|N3/E1b/0/300/fixed_0.30|heldout|tiny|65.74695794080482|79.25681321288533|204|4|
|N3/E1b/0/300/fixed_0.30|heldout|medium|84.02024920924299|91.2249714479258|168|4|
|N3/E1b/0/300/fixed_0.30|heldout|large|90.12629562384897|94.80023411626078|177|4|
|prototype/E1b/0/500/selected|fit|tiny|67.20151081263727|79.37681664982803|440|12|
|prototype/E1b/0/500/selected|fit|medium|81.19797092193613|89.58557412178203|440|12|
|prototype/E1b/0/500/selected|fit|large|88.5232144657678|93.9004406200458|440|12|
|prototype/E1b/0/500/selected|heldout|tiny|71.61393956845473|83.38295557441859|204|4|
|prototype/E1b/0/500/selected|heldout|medium|81.1551051065869|89.52471834715928|168|4|
|prototype/E1b/0/500/selected|heldout|large|88.16808609954776|93.70679225740595|177|4|
|prototype/E1b/0/500/fixed_0.30|fit|tiny|67.96901640715222|79.99850448286412|440|12|
|prototype/E1b/0/500/fixed_0.30|fit|medium|79.84535514241723|88.7565658223901|440|12|
|prototype/E1b/0/500/fixed_0.30|fit|large|87.14228010290162|93.11651287350122|440|12|
|prototype/E1b/0/500/fixed_0.30|heldout|tiny|70.51980887446331|82.65141046077096|204|4|
|prototype/E1b/0/500/fixed_0.30|heldout|medium|78.59490437982632|87.94632835727927|168|4|
|prototype/E1b/0/500/fixed_0.30|heldout|large|86.4017164966567|92.6932144743765|177|4|
|N2/E1b/0/500/selected|fit|tiny|64.38616338890365|76.79024138164482|440|12|
|N2/E1b/0/500/selected|fit|medium|82.31277386516176|90.25815803059776|440|12|
|N2/E1b/0/500/selected|fit|large|88.48236169352543|93.87785950563342|440|12|
|N2/E1b/0/500/selected|heldout|tiny|71.3908156795261|83.26116738663632|204|4|
|N2/E1b/0/500/selected|heldout|medium|82.73211926414379|90.48507335736069|168|4|
|N2/E1b/0/500/selected|heldout|large|88.10374550687084|93.66880196429324|177|4|
|N2/E1b/0/500/fixed_0.30|fit|tiny|60.033616194084196|73.24925892363818|440|12|
|N2/E1b/0/500/fixed_0.30|fit|medium|81.4887671597886|89.7252122310325|440|12|
|N2/E1b/0/500/fixed_0.30|fit|large|88.60287203969501|93.93943267919695|440|12|
|N2/E1b/0/500/fixed_0.30|heldout|tiny|67.91623300608832|80.80314032722744|204|4|
|N2/E1b/0/500/fixed_0.30|heldout|medium|83.150304166327|90.70954019216198|168|4|
|N2/E1b/0/500/fixed_0.30|heldout|large|88.91850387010395|94.12619442315052|177|4|
|N3/E1b/0/500/selected|fit|tiny|64.38616338890365|76.79024138164482|440|12|
|N3/E1b/0/500/selected|fit|medium|82.31277386516176|90.25815803059776|440|12|
|N3/E1b/0/500/selected|fit|large|88.48236169352543|93.87785950563342|440|12|
|N3/E1b/0/500/selected|heldout|tiny|71.3908156795261|83.26116738663632|204|4|
|N3/E1b/0/500/selected|heldout|medium|82.73211926414379|90.48507335736069|168|4|
|N3/E1b/0/500/selected|heldout|large|88.10374550687084|93.66880196429324|177|4|
|N3/E1b/0/500/fixed_0.30|fit|tiny|60.033616194084196|73.24925892363818|440|12|
|N3/E1b/0/500/fixed_0.30|fit|medium|81.4887671597886|89.7252122310325|440|12|
|N3/E1b/0/500/fixed_0.30|fit|large|88.60287203969501|93.93943267919695|440|12|
|N3/E1b/0/500/fixed_0.30|heldout|tiny|67.91623300608832|80.80314032722744|204|4|
|N3/E1b/0/500/fixed_0.30|heldout|medium|83.150304166327|90.70954019216198|168|4|
|N3/E1b/0/500/fixed_0.30|heldout|large|88.91850387010395|94.12619442315052|177|4|
|prototype/E1b/1/0/selected|fit|tiny|37.21052726183628|52.88830227089229|440|12|
|prototype/E1b/1/0/selected|fit|medium|69.01233495527424|81.5729992817674|440|12|
|prototype/E1b/1/0/selected|fit|large|79.84867927401652|88.7568521342128|440|12|
|prototype/E1b/1/0/selected|heldout|tiny|42.380269695625714|58.9865918292956|204|4|
|prototype/E1b/1/0/selected|heldout|medium|72.40287806511286|83.82625056442939|168|4|
|prototype/E1b/1/0/selected|heldout|large|82.31759048570571|90.22134764734975|177|4|
|prototype/E1b/1/0/fixed_0.30|fit|tiny|51.212670701341374|66.41845503377111|440|12|
|prototype/E1b/1/0/fixed_0.30|fit|medium|79.44210709663791|88.49382716383411|440|12|
|prototype/E1b/1/0/fixed_0.30|fit|large|87.53249634797417|93.33468878983108|440|12|
|prototype/E1b/1/0/fixed_0.30|heldout|tiny|56.70118845556163|72.06923364999824|204|4|
|prototype/E1b/1/0/fixed_0.30|heldout|medium|81.25939148743971|89.5422221874469|168|4|
|prototype/E1b/1/0/fixed_0.30|heldout|large|89.13413651729758|94.21732283697943|177|4|
|N2/E1b/1/0/selected|fit|tiny|63.30890604344511|75.57374921182968|440|12|
|N2/E1b/1/0/selected|fit|medium|83.86199414616327|91.20405890381238|440|12|
|N2/E1b/1/0/selected|fit|large|89.33898629422545|94.3563996450589|440|12|
|N2/E1b/1/0/selected|heldout|tiny|69.03553247660662|81.54428233465148|204|4|
|N2/E1b/1/0/selected|heldout|medium|81.98247473418897|90.02339082688958|168|4|
|N2/E1b/1/0/selected|heldout|large|89.07161653671162|94.21334037228598|177|4|
|N2/E1b/1/0/fixed_0.30|fit|tiny|61.297742119863294|74.18662158370852|440|12|
|N2/E1b/1/0/fixed_0.30|fit|medium|83.95563298751763|91.25295830085388|440|12|
|N2/E1b/1/0/fixed_0.30|fit|large|90.05321810816663|94.75537565794782|440|12|
|N2/E1b/1/0/fixed_0.30|heldout|tiny|67.88960578850504|80.74808155987903|204|4|
|N2/E1b/1/0/fixed_0.30|heldout|medium|82.60235463586031|90.37454636148361|168|4|
|N2/E1b/1/0/fixed_0.30|heldout|large|90.17539813828688|94.82842252910056|177|4|
|N3/E1b/1/0/selected|fit|tiny|63.30890604344511|75.57374921182968|440|12|
|N3/E1b/1/0/selected|fit|medium|83.86199414616327|91.20405890381238|440|12|
|N3/E1b/1/0/selected|fit|large|89.33898629422545|94.3563996450589|440|12|
|N3/E1b/1/0/selected|heldout|tiny|69.03553247660662|81.54428233465148|204|4|
|N3/E1b/1/0/selected|heldout|medium|81.98247473418897|90.02339082688958|168|4|
|N3/E1b/1/0/selected|heldout|large|89.07161653671162|94.21334037228598|177|4|
|N3/E1b/1/0/fixed_0.30|fit|tiny|61.297742119863294|74.18662158370852|440|12|
|N3/E1b/1/0/fixed_0.30|fit|medium|83.95563298751763|91.25295830085388|440|12|
|N3/E1b/1/0/fixed_0.30|fit|large|90.05321810816663|94.75537565794782|440|12|
|N3/E1b/1/0/fixed_0.30|heldout|tiny|67.88960578850504|80.74808155987903|204|4|
|N3/E1b/1/0/fixed_0.30|heldout|medium|82.60235463586031|90.37454636148361|168|4|
|N3/E1b/1/0/fixed_0.30|heldout|large|90.17539813828688|94.82842252910056|177|4|
|prototype/E1b/1/300/selected|fit|tiny|65.67174471298742|78.36412487595932|440|12|
|prototype/E1b/1/300/selected|fit|medium|81.94980266987734|90.04321921223045|440|12|
|prototype/E1b/1/300/selected|fit|large|89.14816965788854|94.2508886679711|440|12|
|prototype/E1b/1/300/selected|heldout|tiny|69.8595574705658|82.13561903384465|204|4|
|prototype/E1b/1/300/selected|heldout|medium|82.08942552115975|90.08876277082757|168|4|
|prototype/E1b/1/300/selected|heldout|large|89.41814316573547|94.40767480213094|177|4|
|prototype/E1b/1/300/fixed_0.30|fit|tiny|68.71520799673571|80.74583449517563|440|12|
|prototype/E1b/1/300/fixed_0.30|fit|medium|81.46251296042327|89.74720990802159|440|12|
|prototype/E1b/1/300/fixed_0.30|fit|large|88.00356146091899|93.60485635395331|440|12|
|prototype/E1b/1/300/fixed_0.30|heldout|tiny|71.20361914476801|83.06393124633541|204|4|
|prototype/E1b/1/300/fixed_0.30|heldout|medium|80.67846831433815|89.23844548758073|168|4|
|prototype/E1b/1/300/fixed_0.30|heldout|large|87.85299165000883|93.52676787035155|177|4|
|N2/E1b/1/300/selected|fit|tiny|60.7554437393294|73.61549117415284|440|12|
|N2/E1b/1/300/selected|fit|medium|84.17321814682903|91.37419165433012|440|12|
|N2/E1b/1/300/selected|fit|large|89.7508085853239|94.58711732585893|440|12|
|N2/E1b/1/300/selected|heldout|tiny|68.99354315942598|81.58424237567844|204|4|
|N2/E1b/1/300/selected|heldout|medium|84.37452244937357|91.46155722370602|168|4|
|N2/E1b/1/300/selected|heldout|large|89.78584029425224|94.61364192699114|177|4|
|N2/E1b/1/300/fixed_0.30|fit|tiny|56.43883844691001|70.32227998011467|440|12|
|N2/E1b/1/300/fixed_0.30|fit|medium|83.11498626063617|90.72347077261595|440|12|
|N2/E1b/1/300/fixed_0.30|fit|large|89.95836556633265|94.70259120570775|440|12|
|N2/E1b/1/300/fixed_0.30|heldout|tiny|64.43611614411984|78.26313474989104|204|4|
|N2/E1b/1/300/fixed_0.30|heldout|medium|84.21582932620552|91.34652164676532|168|4|
|N2/E1b/1/300/fixed_0.30|heldout|large|90.3903962772589|94.94698638407527|177|4|
|N3/E1b/1/300/selected|fit|tiny|60.7554437393294|73.61549117415284|440|12|
|N3/E1b/1/300/selected|fit|medium|84.17321814682903|91.37419165433012|440|12|
|N3/E1b/1/300/selected|fit|large|89.7508085853239|94.58711732585893|440|12|
|N3/E1b/1/300/selected|heldout|tiny|68.99354315942598|81.58424237567844|204|4|
|N3/E1b/1/300/selected|heldout|medium|84.37452244937357|91.46155722370602|168|4|
|N3/E1b/1/300/selected|heldout|large|89.78584029425224|94.61364192699114|177|4|
|N3/E1b/1/300/fixed_0.30|fit|tiny|56.43883844691001|70.32227998011467|440|12|
|N3/E1b/1/300/fixed_0.30|fit|medium|83.11498626063617|90.72347077261595|440|12|
|N3/E1b/1/300/fixed_0.30|fit|large|89.95836556633265|94.70259120570775|440|12|
|N3/E1b/1/300/fixed_0.30|heldout|tiny|64.43611614411984|78.26313474989104|204|4|
|N3/E1b/1/300/fixed_0.30|heldout|medium|84.21582932620552|91.34652164676532|168|4|
|N3/E1b/1/300/fixed_0.30|heldout|large|90.3903962772589|94.94698638407527|177|4|
|prototype/E1b/1/500/selected|fit|tiny|68.23281508244214|80.11611288946976|440|12|
|prototype/E1b/1/500/selected|fit|medium|82.33364611860388|90.27259222776979|440|12|
|prototype/E1b/1/500/selected|fit|large|88.91259408455242|94.11777942900882|440|12|
|prototype/E1b/1/500/selected|heldout|tiny|72.87654318237844|84.20281636298478|204|4|
|prototype/E1b/1/500/selected|heldout|medium|82.61603987949755|90.41274928741056|168|4|
|prototype/E1b/1/500/selected|heldout|large|88.70200408190458|94.00941315730972|177|4|
|prototype/E1b/1/500/fixed_0.30|fit|tiny|70.02504622847792|81.66876563110642|440|12|
|prototype/E1b/1/500/fixed_0.30|fit|medium|81.12492538159212|89.54037178117856|440|12|
|prototype/E1b/1/500/fixed_0.30|fit|large|87.45004914428627|93.2891142918304|440|12|
|prototype/E1b/1/500/fixed_0.30|heldout|tiny|72.80859190673871|84.16817850416497|204|4|
|prototype/E1b/1/500/fixed_0.30|heldout|medium|80.46425192877183|89.11634399295139|168|4|
|prototype/E1b/1/500/fixed_0.30|heldout|large|86.76883138195217|92.90605291298456|177|4|
|N2/E1b/1/500/selected|fit|tiny|59.13577037062222|72.81134537496357|440|12|
|N2/E1b/1/500/selected|fit|medium|83.55331368022827|90.991439604473|440|12|
|N2/E1b/1/500/selected|fit|large|89.4302641659342|94.40824863490172|440|12|
|N2/E1b/1/500/selected|heldout|tiny|66.8866264134158|80.09826936123034|204|4|
|N2/E1b/1/500/selected|heldout|medium|83.87980464074508|91.15612765469454|168|4|
|N2/E1b/1/500/selected|heldout|large|89.41815134529165|94.40954570533727|177|4|
|N2/E1b/1/500/fixed_0.30|fit|tiny|54.13035148673029|68.59717817041401|440|12|
|N2/E1b/1/500/fixed_0.30|fit|medium|82.16584580287834|90.12809629475375|440|12|
|N2/E1b/1/500/fixed_0.30|fit|large|89.47638364191266|94.42982521401062|440|12|
|N2/E1b/1/500/fixed_0.30|heldout|tiny|61.94363632372456|76.40664977290191|204|4|
|N2/E1b/1/500/fixed_0.30|heldout|medium|83.4026029668085|90.84664019663136|168|4|
|N2/E1b/1/500/fixed_0.30|heldout|large|90.0524188231804|94.76105114607726|177|4|
|N3/E1b/1/500/selected|fit|tiny|59.13577037062222|72.81134537496357|440|12|
|N3/E1b/1/500/selected|fit|medium|83.55331368022827|90.991439604473|440|12|
|N3/E1b/1/500/selected|fit|large|89.4302641659342|94.40824863490172|440|12|
|N3/E1b/1/500/selected|heldout|tiny|66.8866264134158|80.09826936123034|204|4|
|N3/E1b/1/500/selected|heldout|medium|83.87980464074508|91.15612765469454|168|4|
|N3/E1b/1/500/selected|heldout|large|89.41815134529165|94.40954570533727|177|4|
|N3/E1b/1/500/fixed_0.30|fit|tiny|54.13035148673029|68.59717817041401|440|12|
|N3/E1b/1/500/fixed_0.30|fit|medium|82.16584580287834|90.12809629475375|440|12|
|N3/E1b/1/500/fixed_0.30|fit|large|89.47638364191266|94.42982521401062|440|12|
|N3/E1b/1/500/fixed_0.30|heldout|tiny|61.94363632372456|76.40664977290191|204|4|
|N3/E1b/1/500/fixed_0.30|heldout|medium|83.4026029668085|90.84664019663136|168|4|
|N3/E1b/1/500/fixed_0.30|heldout|large|90.0524188231804|94.76105114607726|177|4|

## Teacher agreement and stability

Teacher agreement uses fit12 predicted D2 masks only (not GT), patient mean IoU. Snapshot monitors use all fit12 codes; every50-batch panel trajectory is in E1b_seed*/monitors.jsonl.

|Readout/model/seed/batch/point|Teacher agreement mean|Code std|Cross-image cosine|K8 usage|N2/N3 choice|
|---|---:|---:|---:|---|---|
|prototype/E0/0/0/selected|94.6421|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|8|
|prototype/E0/0/0/fixed_0.30|86.2712|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|8|
|N2/E0/0/0/selected|99.4665|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|6|
|N2/E0/0/0/fixed_0.30|99.4665|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|6|
|N3/E0/0/0/selected|99.4665|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|6|
|N3/E0/0/0/fixed_0.30|99.4665|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|6|
|prototype/E0/1/0/selected|94.6421|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|8|
|prototype/E0/1/0/fixed_0.30|86.2712|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|8|
|N2/E0/1/0/selected|99.0460|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|3|
|N2/E0/1/0/fixed_0.30|99.0460|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|3|
|N3/E0/1/0/selected|99.0460|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|3|
|N3/E0/1/0/fixed_0.30|99.0460|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|3|
|prototype/E1b/0/0/selected|74.7693|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|8|
|prototype/E1b/0/0/fixed_0.30|86.2712|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|8|
|N2/E1b/0/0/selected|94.8434|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|6|
|N2/E1b/0/0/fixed_0.30|99.4665|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|6|
|N3/E1b/0/0/selected|94.8434|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|6|
|N3/E1b/0/0/fixed_0.30|99.4665|0.02119437|0.92481345|[0.16038381261595547, 0.07490723562152134, 0.05650220315398887, 0.10602195423623995, 0.17013760049474336, 0.20217319882498455, 0.08080357142857143, 0.14907042362399506]|6|
|prototype/E1b/0/300/selected|93.0634|0.03291225|0.13156863|[0.3509962507730365, 0.06890267470624613, 0.14544874768089053, 0.06095199443413729, 0.07421536796536797, 0.05305639301175016, 0.07338242115027829, 0.17304615027829315]|8|
|prototype/E1b/0/300/fixed_0.30|91.5961|0.03291225|0.13156863|[0.3509962507730365, 0.06890267470624613, 0.14544874768089053, 0.06095199443413729, 0.07421536796536797, 0.05305639301175016, 0.07338242115027829, 0.17304615027829315]|8|
|N2/E1b/0/300/selected|95.3272|0.03291225|0.13156863|[0.3509962507730365, 0.06890267470624613, 0.14544874768089053, 0.06095199443413729, 0.07421536796536797, 0.05305639301175016, 0.07338242115027829, 0.17304615027829315]|4|
|N2/E1b/0/300/fixed_0.30|94.6604|0.03291225|0.13156863|[0.3509962507730365, 0.06890267470624613, 0.14544874768089053, 0.06095199443413729, 0.07421536796536797, 0.05305639301175016, 0.07338242115027829, 0.17304615027829315]|4|
|N3/E1b/0/300/selected|95.3272|0.03291225|0.13156863|[0.3509962507730365, 0.06890267470624613, 0.14544874768089053, 0.06095199443413729, 0.07421536796536797, 0.05305639301175016, 0.07338242115027829, 0.17304615027829315]|4|
|N3/E1b/0/300/fixed_0.30|94.6604|0.03291225|0.13156863|[0.3509962507730365, 0.06890267470624613, 0.14544874768089053, 0.06095199443413729, 0.07421536796536797, 0.05305639301175016, 0.07338242115027829, 0.17304615027829315]|4|
|prototype/E1b/0/500/selected|91.4795|0.03330170|0.12815256|[0.1294584879406308, 0.059640731292517006, 0.2993351886209029, 0.059799203772418055, 0.1527549087816945, 0.07478644867037725, 0.17091256957328385, 0.05331246134817563]|8|
|prototype/E1b/0/500/fixed_0.30|88.9607|0.03330170|0.12815256|[0.1294584879406308, 0.059640731292517006, 0.2993351886209029, 0.059799203772418055, 0.1527549087816945, 0.07478644867037725, 0.17091256957328385, 0.05331246134817563]|8|
|N2/E1b/0/500/selected|94.2719|0.03330170|0.12815256|[0.1294584879406308, 0.059640731292517006, 0.2993351886209029, 0.059799203772418055, 0.1527549087816945, 0.07478644867037725, 0.17091256957328385, 0.05331246134817563]|5|
|N2/E1b/0/500/fixed_0.30|93.7634|0.03330170|0.12815256|[0.1294584879406308, 0.059640731292517006, 0.2993351886209029, 0.059799203772418055, 0.1527549087816945, 0.07478644867037725, 0.17091256957328385, 0.05331246134817563]|5|
|N3/E1b/0/500/selected|94.2719|0.03330170|0.12815256|[0.1294584879406308, 0.059640731292517006, 0.2993351886209029, 0.059799203772418055, 0.1527549087816945, 0.07478644867037725, 0.17091256957328385, 0.05331246134817563]|5|
|N3/E1b/0/500/fixed_0.30|93.7634|0.03330170|0.12815256|[0.1294584879406308, 0.059640731292517006, 0.2993351886209029, 0.059799203772418055, 0.1527549087816945, 0.07478644867037725, 0.17091256957328385, 0.05331246134817563]|5|
|prototype/E1b/1/0/selected|74.7693|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|8|
|prototype/E1b/1/0/fixed_0.30|86.2712|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|8|
|N2/E1b/1/0/selected|95.5356|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|3|
|N2/E1b/1/0/fixed_0.30|99.0460|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|3|
|N3/E1b/1/0/selected|95.5356|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|3|
|N3/E1b/1/0/fixed_0.30|99.0460|0.02119437|0.92481345|[0.20448457792207791, 0.15416859925788498, 0.14451047464440323, 0.08067215522572665, 0.2531394944341373, 0.056740878169449595, 0.07069998453927025, 0.035583835807050095]|3|
|prototype/E1b/1/300/selected|92.7132|0.03298010|0.12654611|[0.33034361471861473, 0.05619782003710575, 0.07289444186765616, 0.1646026592455164, 0.07781675170068027, 0.17401534477427336, 0.05654278756957328, 0.06758658008658008]|8|
|prototype/E1b/1/300/fixed_0.30|91.1267|0.03298010|0.12654611|[0.33034361471861473, 0.05619782003710575, 0.07289444186765616, 0.1646026592455164, 0.07781675170068027, 0.17401534477427336, 0.05654278756957328, 0.06758658008658008]|8|
|N2/E1b/1/300/selected|95.7143|0.03298010|0.12654611|[0.33034361471861473, 0.05619782003710575, 0.07289444186765616, 0.1646026592455164, 0.07781675170068027, 0.17401534477427336, 0.05654278756957328, 0.06758658008658008]|4|
|N2/E1b/1/300/fixed_0.30|94.3960|0.03298010|0.12654611|[0.33034361471861473, 0.05619782003710575, 0.07289444186765616, 0.1646026592455164, 0.07781675170068027, 0.17401534477427336, 0.05654278756957328, 0.06758658008658008]|4|
|N3/E1b/1/300/selected|95.7143|0.03298010|0.12654611|[0.33034361471861473, 0.05619782003710575, 0.07289444186765616, 0.1646026592455164, 0.07781675170068027, 0.17401534477427336, 0.05654278756957328, 0.06758658008658008]|4|
|N3/E1b/1/300/fixed_0.30|94.3960|0.03298010|0.12654611|[0.33034361471861473, 0.05619782003710575, 0.07289444186765616, 0.1646026592455164, 0.07781675170068027, 0.17401534477427336, 0.05654278756957328, 0.06758658008658008]|4|
|prototype/E1b/1/500/selected|92.1449|0.03325337|0.07578374|[0.23496250773036487, 0.18029529993815707, 0.053519248608534326, 0.0735273654916512, 0.05949868583797155, 0.04452593537414966, 0.18923160173160172, 0.16443935528756956]|8|
|prototype/E1b/1/500/fixed_0.30|89.6622|0.03325337|0.07578374|[0.23496250773036487, 0.18029529993815707, 0.053519248608534326, 0.0735273654916512, 0.05949868583797155, 0.04452593537414966, 0.18923160173160172, 0.16443935528756956]|8|
|N2/E1b/1/500/selected|94.7915|0.03325337|0.07578374|[0.23496250773036487, 0.18029529993815707, 0.053519248608534326, 0.0735273654916512, 0.05949868583797155, 0.04452593537414966, 0.18923160173160172, 0.16443935528756956]|3|
|N2/E1b/1/500/fixed_0.30|93.0357|0.03325337|0.07578374|[0.23496250773036487, 0.18029529993815707, 0.053519248608534326, 0.0735273654916512, 0.05949868583797155, 0.04452593537414966, 0.18923160173160172, 0.16443935528756956]|3|
|N3/E1b/1/500/selected|94.7915|0.03325337|0.07578374|[0.23496250773036487, 0.18029529993815707, 0.053519248608534326, 0.0735273654916512, 0.05949868583797155, 0.04452593537414966, 0.18923160173160172, 0.16443935528756956]|3|
|N3/E1b/1/500/fixed_0.30|93.0357|0.03325337|0.07578374|[0.23496250773036487, 0.18029529993815707, 0.053519248608534326, 0.0735273654916512, 0.05949868583797155, 0.04452593537414966, 0.18923160173160172, 0.16443935528756956]|3|

## Evidence and ledger

Producer: score_report.py. Exact slice confusion counts: scoring_counts/. All grid scores and mean-slice metrics: all_results.json; fit-only choices: selected_thresholds.json. Predictions were sealed in every readout/seal.json and stageA_seal.json before label opens. Each label-row access with patient/offset/length/hash: fit_label_reads.jsonl and heldout_label_reads.jsonl. All image/feature accesses: access.jsonl. Protocol and launch hashes retained.

Original validation labels: ZERO. Heldout teacher-mask reads: ZERO. Labels never enter training, K8 fitting or prototype/naming calculations.

## UNVERIFIED

- External-cohort/scanner generalization and clinical applicability; no external data accessed.
- Unbiased development generalization: prior D2/F1 choices already used these patients.
- Robustness beyond two seeds and four held-out patients.
- Effects of alternative thresholds, architectures or cues: not tested.
- No validation efficacy claim.

Temporary E2 code arrays were removed only after hash-verified sealed readouts; digests and regeneration checkpoint paths remain in E1b_seed*/temporary_removal_receipt.json. All checkpoints and predictions are retained. All earlier source, experiments and artifacts remain unchanged.
