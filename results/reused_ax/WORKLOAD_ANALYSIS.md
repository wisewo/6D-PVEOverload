# 워크로드 분석

유형은 각 데이터셋 Day 1–3 입력 창 분포에서 정했다. 유형 규칙은 겹칠 때 양쪽이 계속 0인 비활성형, 간헐형, 급변형, 추세형, 반복형, 안정형 순서로 적용한다. 간헐형은 한 자원 이상에서 0과 양수 사이 전환이 발생하고 그 빈도가 학습 상위 구간에 들어간 창이다. 반복 점수는 3·6·12시점 양의 자기상관이다. 교차상관의 양의 lag는 CPU가 메모리보다 먼저 관측됨을 뜻한다. 상수 입력의 상관은 미정이다.

| 데이터셋 | 유형 | Day 5 창 |
|---|---|---:|
| alibaba | other | 92064 |
| alibaba | stable | 116690 |
| alibaba | repeating | 49534 |
| alibaba | trending | 82986 |
| alibaba | bursty | 86043 |
| alibaba | intermittent | 13470 |
| alibaba | idle | 0 |

alibaba 학습 Task 간 분포 (각 Task 동일 가중치)

{"cpu_mean": {"tasks": 1529, "mean_quantiles": [0.000516591350895868, 0.0037396447880251936, 0.011921834847177461], "variance_quantiles": [4.090220825054427e-09, 6.979663338268732e-07, 1.953414604462688e-05], "between_task_sd": 0.005767182645366289}, "mem_mean": {"tasks": 1529, "mean_quantiles": [0.008097998429576134, 0.015154622109464246, 0.02822150521118332], "variance_quantiles": [6.692322015251686e-09, 2.726652435647433e-07, 6.569173062326145e-06], "between_task_sd": 0.00813693961356143}}

학습 경계와 표본 해시: `{"days": [1, 2, 3], "fit_cohort": {"days": [1, 2, 3], "count": 65536, "sha256": "0b2db72f3ab0c0901335313fc1609c36f6ad8e9c42e1aca0b42cfd24de30aa96"}, "mean": [0.005216494502966595, 0.01590040463426966], "scale": [0.006319204766179643, 0.008426498145049855], "spike_threshold": [0.0010555556509643793, 0.00019823387265205383], "bounds": {"cpu_active_fraction": [1.0, 1.0], "cpu_switch_frequency": [0.0, 0.0], "cpu_signed_change": [-0.00011111097410321236, 8.33333469927311e-05], "cpu_acf1": [0.1946828851452173, 0.5886975542865052], "cpu_acf3": [0.015741913081751224, 0.3842534231267382], "cpu_acf6": [-0.027798402977720283, 0.34044833871577335], "cpu_acf12": [0.014755104247233542, 0.40624341137767844], "cpu_mean": [0.001929338255043452, 0.005232638873470326], "cpu_sd": [0.00010219011265315968, 0.00037581361852277555], "cpu_mean_abs_delta": [7.904381693705268e-05, 0.00022909678923694983], "cpu_spike_frequency": [0.0, 0.0], "cpu_slope": [-4.455312965032847e-06, 3.3335417063663835e-06], "cpu_zero": [0.0, 0.0], "cpu_level_gap": [-0.5201851134047736, 0.0025548104707946244], "cpu_scale_gap": [-0.9838286435660258, -0.9405283366454387], "mem_active_fraction": [1.0, 1.0], "mem_switch_frequency": [0.0, 0.0], "mem_signed_change": [-5.1995739340782166e-06, 9.359978139400482e-05], "mem_acf1": [0.3878317899227991, 0.7605067831408938], "mem_acf3": [0.0164900277394823, 0.4432458943843716], "mem_acf6": [-0.148646976552034, 0.24440530488579368], "mem_acf12": [-0.16879332071324604, 0.2892052008532807], "mem_mean": [0.013833299783679346, 0.015480324781189362], "mem_sd": [5.8322525660293154e-05, 0.0001021223485166785], "mem_mean_abs_delta": [3.165217197459677e-05, 6.149555354014687e-05], "mem_spike_frequency": [0.0, 0.0], "mem_slope": [-4.235663167808367e-07, 3.237342057020768e-06], "mem_zero": [0.0, 0.0], "mem_level_gap": [-0.24531007009176592, -0.04985224536328596], "mem_scale_gap": [-0.9930786757848449, -0.9878808080463805], "cpu_mem_lag-3": [-0.1190234630648499, 0.15668013100131326], "cpu_mem_lag-2": [-0.11330020586892339, 0.15388147285569104], "cpu_mem_lag-1": [-0.11896981124926777, 0.15207363026551546], "cpu_mem_lag0": [-0.12066446242577855, 0.15439315234110568], "cpu_mem_lag1": [-0.14060947294403756, 0.13418384745503353], "cpu_mem_lag2": [-0.14248488962567346, 0.13282902191602253], "cpu_mem_lag3": [-0.13867557762851063, 0.14015172384796493], "level_gap": [0.31205822158645885, 0.7061051510662673], "volatility": [0.01340795590625363, 0.03908838268515323], "trend_strength": [0.01593662633617357, 0.06587966518031743], "repeat_strength": [0.4617773920035913, 0.7296583264045223], "spike_frequency": [0.0, 0.043478260869565216], "switch_frequency": [0.0, 0.0], "zero_fraction": [0.0, 0.0], "train_task_cpu_mean": [0.0021001687492560135, 0.0056315677770864435], "train_task_cpu_variance": [1.406299324924665e-07, 2.9093412451591425e-06], "train_task_mem_mean": [0.013829097339666117, 0.015422293550570575], "train_task_mem_variance": [6.377838472533908e-08, 9.067757378565904e-07]}}`

| borg | other | 418851 |
| borg | stable | 403406 |
| borg | repeating | 334168 |
| borg | trending | 189543 |
| borg | bursty | 425690 |
| borg | intermittent | 2190 |
| borg | idle | 0 |

borg 학습 Task 간 분포 (각 Task 동일 가중치)

{"cpu_mean": {"tasks": 17560, "mean_quantiles": [0.00019095633059809254, 0.002480652962085085, 0.016766860776260207], "variance_quantiles": [2.5782754493516765e-10, 2.769401489499235e-06, 6.567589078708793e-05], "between_task_sd": 0.016826056263349164}, "mem_mean": {"tasks": 17560, "mean_quantiles": [0.0011750159192844794, 0.004925297519086864, 0.022838795427794326], "variance_quantiles": [5.885477281965369e-10, 8.746463965041517e-08, 2.074152704610376e-05], "between_task_sd": 0.015710364070836383}}

학습 경계와 표본 해시: `{"days": [1, 2, 3], "fit_cohort": {"days": [1, 2, 3], "count": 65536, "sha256": "1deabd0f36a0030c686ed32902acafe3636198ce3699cf778d9dc4a7e3f39841"}, "mean": [0.006921751302634925, 0.010023663621101247], "scale": [0.017324691576165084, 0.017765692370796483], "spike_threshold": [0.007080078125, 0.001818690448999405], "bounds": {"cpu_active_fraction": [1.0, 1.0], "cpu_switch_frequency": [0.0, 0.0], "cpu_signed_change": [-4.57763671875e-05, 4.0287268348038197e-05], "cpu_acf1": [0.18764651973740776, 0.5200142143317362], "cpu_acf3": [-0.0925973130512744, 0.16643450812571314], "cpu_acf6": [-0.17343117708163086, 0.09787399718353898], "cpu_acf12": [-0.157147056787388, 0.20540316953399337], "cpu_mean": [0.0005597718360756213, 0.00408515195401075], "cpu_sd": [7.721711087291944e-05, 0.0018278017605483812], "cpu_mean_abs_delta": [6.663280984629755e-05, 0.0011871430375005889], "cpu_spike_frequency": [0.0, 0.0], "cpu_slope": [-2.5370447648405703e-06, 2.1306686761343607e-06], "cpu_zero": [0.0, 0.0], "cpu_level_gap": [-0.3672203593691659, -0.16373159292063263], "cpu_scale_gap": [-0.9955429445578614, -0.8944972986957511], "mem_active_fraction": [1.0, 1.0], "mem_switch_frequency": [0.0, 0.0], "mem_signed_change": [-7.62939453125e-06, 2.2877007722854614e-05], "mem_acf1": [0.4523809523809525, 0.7426721348237296], "mem_acf3": [-0.010355185238763463, 0.3616892082172625], "mem_acf6": [-0.16669286898667215, 0.18910093350048532], "mem_acf12": [-0.18308648545707787, 0.27043359325018956], "mem_mean": [0.003147125244140625, 0.007956186930338541], "mem_sd": [1.2366906501333241e-05, 0.00021434842433375528], "mem_mean_abs_delta": [5.967915058135986e-06, 0.00013775937259197235], "mem_spike_frequency": [0.0, 0.0], "mem_slope": [-4.2127526324728263e-07, 9.254787279211956e-07], "mem_zero": [0.0, 0.0], "mem_level_gap": [-0.38706841441566225, -0.11637467584214482], "mem_scale_gap": [-0.9993038882896755, -0.9879346990896846], "cpu_mem_lag-3": [-0.1453466968559436, 0.13017798863414745], "cpu_mem_lag-2": [-0.09479876620602556, 0.17976174192440583], "cpu_mem_lag-1": [-0.015776557909716597, 0.3006179001991198], "cpu_mem_lag0": [0.20657313467898347, 0.6624775321365405], "cpu_mem_lag1": [0.08845995625754698, 0.4543432019977429], "cpu_mem_lag2": [-0.019130617544523627, 0.28955304201568305], "cpu_mem_lag3": [-0.07560848784324835, 0.21076164537669845], "level_gap": [0.2756457090619369, 0.4059888194911735], "volatility": [0.003096374500139134, 0.06453506243537158], "trend_strength": [0.002783567134708321, 0.046408065654473016], "repeat_strength": [0.3282555200222155, 0.5956718658417585], "spike_frequency": [0.0, 0.0], "switch_frequency": [0.0, 0.0], "zero_fraction": [0.0, 0.0], "train_task_cpu_mean": [0.0008732293246148695, 0.004916804414220923], "train_task_cpu_variance": [1.9491100772255938e-07, 1.0371405989980647e-05], "train_task_mem_mean": [0.003153077410987801, 0.00832600930440191], "train_task_mem_variance": [1.0598053604445233e-08, 1.0985252108329077e-06]}}`


| 도메인 | 유형 | 서버 | 창 | 전문가 | MAE | 최적 빈도 | Oracle 여지 |
|---|---|---:|---:|---|---:|---:|---:|
| alibaba | type/other | 100 | 92064 | dlinear | 0.00018292 | 7.1% | 4.9966e-05 |
| alibaba | type/stable | 100 | 116690 | dlinear | 7.6049e-05 | 6.0% | 3.1442e-05 |
| alibaba | type/repeating | 100 | 49534 | dlinear | 0.00012683 | 7.5% | 4.0009e-05 |
| alibaba | type/trending | 98 | 82986 | dlinear | 0.00037137 | 6.1% | 0.00017963 |
| alibaba | type/bursty | 98 | 86043 | dlinear | 0.0007867 | 7.0% | 0.0003056 |
| alibaba | type/intermittent | 8 | 13470 | dlinear | 8.0861e-05 | 0.7% | 5.1295e-05 |
| alibaba | type/other | 100 | 92064 | itransformer | 0.00017234 | 7.7% | 3.9384e-05 |
| alibaba | type/stable | 100 | 116690 | itransformer | 5.7982e-05 | 7.8% | 1.3374e-05 |
| alibaba | type/repeating | 100 | 49534 | itransformer | 0.00011178 | 10.9% | 2.4958e-05 |
| alibaba | type/trending | 98 | 82986 | itransformer | 0.00026539 | 12.5% | 7.3644e-05 |
| alibaba | type/bursty | 98 | 86043 | itransformer | 0.00068237 | 9.4% | 0.00020127 |
| alibaba | type/intermittent | 8 | 13470 | itransformer | 4.8277e-05 | 6.8% | 1.8711e-05 |
| alibaba | type/other | 100 | 92064 | lightgbm | 0.0001942 | 11.3% | 6.1242e-05 |
| alibaba | type/stable | 100 | 116690 | lightgbm | 8.8635e-05 | 7.4% | 4.4027e-05 |
| alibaba | type/repeating | 100 | 49534 | lightgbm | 0.00013602 | 9.4% | 4.92e-05 |
| alibaba | type/trending | 98 | 82986 | lightgbm | 0.00031618 | 11.9% | 0.00012444 |
| alibaba | type/bursty | 98 | 86043 | lightgbm | 0.0010017 | 11.1% | 0.00052059 |
| alibaba | type/intermittent | 8 | 13470 | lightgbm | 6.5218e-05 | 5.4% | 3.5653e-05 |
| alibaba | type/other | 100 | 92064 | lstm | 0.00020979 | 6.8% | 7.683e-05 |
| alibaba | type/stable | 100 | 116690 | lstm | 0.00010129 | 2.2% | 5.6678e-05 |
| alibaba | type/repeating | 100 | 49534 | lstm | 0.00015037 | 4.3% | 6.3547e-05 |
| alibaba | type/trending | 98 | 82986 | lstm | 0.00032229 | 7.6% | 0.00013055 |
| alibaba | type/bursty | 98 | 86043 | lstm | 0.00078081 | 6.8% | 0.00029971 |
| alibaba | type/intermittent | 8 | 13470 | lstm | 8.7279e-05 | 2.0% | 5.7713e-05 |
| alibaba | type/other | 100 | 92064 | moving_average | 0.00021559 | 12.4% | 8.2629e-05 |
| alibaba | type/stable | 100 | 116690 | moving_average | 6.595e-05 | 18.4% | 2.1342e-05 |
| alibaba | type/repeating | 100 | 49534 | moving_average | 0.00016621 | 8.4% | 7.9382e-05 |
| alibaba | type/trending | 98 | 82986 | moving_average | 0.00069363 | 4.5% | 0.00050189 |
| alibaba | type/bursty | 98 | 86043 | moving_average | 0.0011652 | 9.2% | 0.0006841 |
| alibaba | type/intermittent | 8 | 13470 | moving_average | 9.4072e-05 | 13.5% | 6.4506e-05 |
| alibaba | type/other | 100 | 92064 | nlinear | 0.00018843 | 6.8% | 5.547e-05 |
| alibaba | type/stable | 100 | 116690 | nlinear | 6.2804e-05 | 5.9% | 1.8197e-05 |
| alibaba | type/repeating | 100 | 49534 | nlinear | 0.00012625 | 7.5% | 3.943e-05 |
| alibaba | type/trending | 98 | 82986 | nlinear | 0.00041409 | 5.0% | 0.00022235 |
| alibaba | type/bursty | 98 | 86043 | nlinear | 0.00084993 | 7.1% | 0.00036884 |
| alibaba | type/intermittent | 8 | 13470 | nlinear | 6.6588e-05 | 4.7% | 3.7022e-05 |
| alibaba | type/other | 100 | 92064 | patchtst | 0.00017233 | 7.6% | 3.9371e-05 |
| alibaba | type/stable | 100 | 116690 | patchtst | 5.9443e-05 | 6.1% | 1.4835e-05 |
| alibaba | type/repeating | 100 | 49534 | patchtst | 0.00011232 | 9.5% | 2.55e-05 |
| alibaba | type/trending | 98 | 82986 | patchtst | 0.00027175 | 12.5% | 8.0013e-05 |
| alibaba | type/bursty | 98 | 86043 | patchtst | 0.00069077 | 8.7% | 0.00020967 |
| alibaba | type/intermittent | 8 | 13470 | patchtst | 5.2957e-05 | 3.8% | 2.3392e-05 |
| alibaba | type/other | 100 | 92064 | persistence | 0.00017917 | 17.3% | 4.6212e-05 |
| alibaba | type/stable | 100 | 116690 | persistence | 5.7957e-05 | 32.2% | 1.3349e-05 |
| alibaba | type/repeating | 100 | 49534 | persistence | 0.0001168 | 22.9% | 2.9979e-05 |
| alibaba | type/trending | 98 | 82986 | persistence | 0.00028818 | 12.2% | 9.6439e-05 |
| alibaba | type/bursty | 98 | 86043 | persistence | 0.00076411 | 17.0% | 0.00028302 |
| alibaba | type/intermittent | 8 | 13470 | persistence | 4.104e-05 | 49.9% | 1.1475e-05 |
| alibaba | type/other | 100 | 92064 | tcn | 0.00018531 | 7.8% | 5.2354e-05 |
| alibaba | type/stable | 100 | 116690 | tcn | 8.7939e-05 | 2.4% | 4.3332e-05 |
| alibaba | type/repeating | 100 | 49534 | tcn | 0.00013314 | 5.0% | 4.6311e-05 |
| alibaba | type/trending | 98 | 82986 | tcn | 0.00027247 | 11.5% | 8.0731e-05 |
| alibaba | type/bursty | 98 | 86043 | tcn | 0.00068002 | 9.1% | 0.00019893 |
| alibaba | type/intermittent | 8 | 13470 | tcn | 7.3286e-05 | 2.6% | 4.3721e-05 |
| alibaba | type/other | 100 | 92064 | transformer | 0.00020986 | 7.2% | 7.6901e-05 |
| alibaba | type/stable | 100 | 116690 | transformer | 0.00012396 | 3.3% | 7.9348e-05 |
| alibaba | type/repeating | 100 | 49534 | transformer | 0.00015976 | 5.1% | 7.2933e-05 |
| alibaba | type/trending | 98 | 82986 | transformer | 0.00031281 | 7.1% | 0.00012107 |
| alibaba | type/bursty | 98 | 86043 | transformer | 0.00078965 | 6.7% | 0.00030855 |
| alibaba | type/intermittent | 8 | 13470 | transformer | 9.6066e-05 | 4.6% | 6.65e-05 |
| alibaba | type/other | 100 | 92064 | tsmixer | 0.00017126 | 8.0% | 3.8303e-05 |
| alibaba | type/stable | 100 | 116690 | tsmixer | 5.7337e-05 | 8.4% | 1.2729e-05 |
| alibaba | type/repeating | 100 | 49534 | tsmixer | 0.00011157 | 9.5% | 2.4748e-05 |
| alibaba | type/trending | 98 | 82986 | tsmixer | 0.0002676 | 9.1% | 7.5863e-05 |
| alibaba | type/bursty | 98 | 86043 | tsmixer | 0.00068353 | 8.0% | 0.00020243 |
| alibaba | type/intermittent | 8 | 13470 | tsmixer | 4.6242e-05 | 6.1% | 1.6676e-05 |
| borg | type/other | 100 | 418851 | dlinear | 0.00044508 | 4.3% | 9.7165e-05 |
| borg | type/stable | 100 | 403406 | dlinear | 9.0644e-05 | 0.4% | 5.7019e-05 |
| borg | type/repeating | 100 | 334168 | dlinear | 0.00027113 | 2.1% | 7.178e-05 |
| borg | type/trending | 100 | 189543 | dlinear | 0.0010465 | 4.2% | 0.00031375 |
| borg | type/bursty | 100 | 425690 | dlinear | 0.0034929 | 3.6% | 0.00098288 |
| borg | type/intermittent | 15 | 2190 | dlinear | 0.0003291 | 1.6% | 8.7819e-05 |
| borg | type/other | 100 | 418851 | itransformer | 0.0004231 | 8.5% | 7.5184e-05 |
| borg | type/stable | 100 | 403406 | itransformer | 3.983e-05 | 6.7% | 6.2058e-06 |
| borg | type/repeating | 100 | 334168 | itransformer | 0.00023159 | 10.3% | 3.2242e-05 |
| borg | type/trending | 100 | 189543 | itransformer | 0.00097269 | 9.2% | 0.0002399 |
| borg | type/bursty | 100 | 425690 | itransformer | 0.0033298 | 7.8% | 0.00081982 |
| borg | type/intermittent | 15 | 2190 | itransformer | 0.0002969 | 16.2% | 5.5621e-05 |
| borg | type/other | 100 | 418851 | lightgbm | 0.000501 | 7.5% | 0.00015308 |
| borg | type/stable | 100 | 403406 | lightgbm | 0.00011234 | 0.9% | 7.8713e-05 |
| borg | type/repeating | 100 | 334168 | lightgbm | 0.00033212 | 3.3% | 0.00013277 |
| borg | type/trending | 100 | 189543 | lightgbm | 0.0012021 | 6.1% | 0.00046929 |
| borg | type/bursty | 100 | 425690 | lightgbm | 0.0038729 | 7.4% | 0.0013629 |
| borg | type/intermittent | 15 | 2190 | lightgbm | 0.00036835 | 3.7% | 0.00012707 |
| borg | type/other | 100 | 418851 | lstm | 0.00047171 | 5.2% | 0.00012379 |
| borg | type/stable | 100 | 403406 | lstm | 0.00013726 | 0.4% | 0.00010364 |
| borg | type/repeating | 100 | 334168 | lstm | 0.00033641 | 2.2% | 0.00013706 |
| borg | type/trending | 100 | 189543 | lstm | 0.0010451 | 6.6% | 0.00031231 |
| borg | type/bursty | 100 | 425690 | lstm | 0.0033864 | 13.6% | 0.00087635 |
| borg | type/intermittent | 15 | 2190 | lstm | 0.00037913 | 2.6% | 0.00013784 |
| borg | type/other | 100 | 418851 | moving_average | 0.00043525 | 17.3% | 8.7338e-05 |
| borg | type/stable | 100 | 403406 | moving_average | 3.7733e-05 | 36.3% | 4.1087e-06 |
| borg | type/repeating | 100 | 334168 | moving_average | 0.00025062 | 18.2% | 5.1273e-05 |
| borg | type/trending | 100 | 189543 | moving_average | 0.0012524 | 14.3% | 0.00051957 |
| borg | type/bursty | 100 | 425690 | moving_average | 0.0039052 | 12.6% | 0.0013952 |
| borg | type/intermittent | 15 | 2190 | moving_average | 0.00030122 | 18.8% | 5.9939e-05 |
| borg | type/other | 100 | 418851 | nlinear | 0.00042749 | 7.7% | 7.9572e-05 |
| borg | type/stable | 100 | 403406 | nlinear | 5.3883e-05 | 1.9% | 2.0259e-05 |
| borg | type/repeating | 100 | 334168 | nlinear | 0.00024523 | 4.5% | 4.5883e-05 |
| borg | type/trending | 100 | 189543 | nlinear | 0.001031 | 5.7% | 0.00029821 |
| borg | type/bursty | 100 | 425690 | nlinear | 0.0034762 | 4.6% | 0.00096619 |
| borg | type/intermittent | 15 | 2190 | nlinear | 0.00030827 | 4.6% | 6.6987e-05 |
| borg | type/other | 100 | 418851 | patchtst | 0.00042343 | 9.0% | 7.5514e-05 |
| borg | type/stable | 100 | 403406 | patchtst | 3.8399e-05 | 11.9% | 4.7745e-06 |
| borg | type/repeating | 100 | 334168 | patchtst | 0.00023088 | 15.3% | 3.153e-05 |
| borg | type/trending | 100 | 189543 | patchtst | 0.00097627 | 8.3% | 0.00024348 |
| borg | type/bursty | 100 | 425690 | patchtst | 0.003359 | 6.5% | 0.00084896 |
| borg | type/intermittent | 15 | 2190 | patchtst | 0.00029549 | 14.8% | 5.4212e-05 |
| borg | type/other | 100 | 418851 | persistence | 0.0004909 | 25.4% | 0.00014298 |
| borg | type/stable | 100 | 403406 | persistence | 3.8821e-05 | 35.5% | 5.1961e-06 |
| borg | type/repeating | 100 | 334168 | persistence | 0.00026089 | 33.6% | 6.1545e-05 |
| borg | type/trending | 100 | 189543 | persistence | 0.0010547 | 29.9% | 0.0003219 |
| borg | type/bursty | 100 | 425690 | persistence | 0.0037487 | 28.1% | 0.0012387 |
| borg | type/intermittent | 15 | 2190 | persistence | 0.00037496 | 23.5% | 0.00013367 |
| borg | type/other | 100 | 418851 | tcn | 0.00050161 | 5.0% | 0.0001537 |
| borg | type/stable | 100 | 403406 | tcn | 0.00015823 | 0.1% | 0.0001246 |
| borg | type/repeating | 100 | 334168 | tcn | 0.00035083 | 1.8% | 0.00015148 |
| borg | type/trending | 100 | 189543 | tcn | 0.0010574 | 6.5% | 0.00032463 |
| borg | type/bursty | 100 | 425690 | tcn | 0.003359 | 6.8% | 0.00084895 |
| borg | type/intermittent | 15 | 2190 | tcn | 0.00039457 | 2.0% | 0.00015328 |
| borg | type/other | 100 | 418851 | transformer | 0.00053488 | 2.3% | 0.00018696 |
| borg | type/stable | 100 | 403406 | transformer | 0.0002238 | 0.1% | 0.00019018 |
| borg | type/repeating | 100 | 334168 | transformer | 0.00038592 | 1.0% | 0.00018657 |
| borg | type/trending | 100 | 189543 | transformer | 0.0011336 | 3.0% | 0.00040085 |
| borg | type/bursty | 100 | 425690 | transformer | 0.0035336 | 3.9% | 0.0010235 |
| borg | type/intermittent | 15 | 2190 | transformer | 0.00041868 | 2.7% | 0.0001774 |
| borg | type/other | 100 | 418851 | tsmixer | 0.00042707 | 7.7% | 7.9158e-05 |
| borg | type/stable | 100 | 403406 | tsmixer | 4.2034e-05 | 5.9% | 8.4093e-06 |
| borg | type/repeating | 100 | 334168 | tsmixer | 0.0002364 | 7.5% | 3.7054e-05 |
| borg | type/trending | 100 | 189543 | tsmixer | 0.00099202 | 6.3% | 0.00025923 |
| borg | type/bursty | 100 | 425690 | tsmixer | 0.0034161 | 5.0% | 0.00090608 |
| borg | type/intermittent | 15 | 2190 | tsmixer | 0.00030529 | 9.4% | 6.4003e-05 |

유형별·연속 특성별 성능과 동률을 분할한 창별 최적 빈도는 workload_model_performance.csv에 있다. Oracle은 정답을 본 뒤 11개 기본 전문가 중 창별 최소 MAE를 선택한 사후 상한이다. 비율의 기준 오차가 0이면 해당 칸은 비어 있다.
