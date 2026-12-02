# Fisher-пакет: исполнение после двух внешних отзывов

Статус: draft к отдельным SPEC/PLAN/code/RUN. Владелец прямо разрешил ограниченный запуск на serv2 и разовую замену закреплённого рецензента доступным независимым рецензентом только для этого пакета. Ресурс16CPU/32GiB,небольшеполовиныфактическисвободных;75минобщийdeadline,0GPU,2GiBвывода. Старыеисточникиread-only,никакойаппаратурыилиautoresearch.

## Уточнения внешних отзывов

Принять: явные af,a2∈[-.1,.1]; независимый h даёт нижнюю составляющую prior-assisted стандартной неопределённостиQ; время до заранее заданной диагностическойuQ/uN; T1-условность; per-column convergence и спектральная оценка ошибки; ожидаемый GaussianKL,а не loglikeвцентральномyприразнойcovariance; проверка фактического убийстваdummycgroupдоP1.

Не принимать автоматическое77Кдлявсегонасадкина30/5К: экран/окружение/прямойвид300Кнеизвестны. **Первый прогон — исторический сухой synthetic-branch,Trad_f=Trad_2=300Квовсехтрёхлокальныхрежимах**,длявоспроизводимостистаройзадачи. ЭтоНЕLN2-qualified. ОставитьperregimeполяTenv_f/Tenv_2/branch/source. Влажнаяветвьпока`not_run_missing_geometry`. Нельзясуммироватьстаруючисленнуюфизикуизамену77Ккакодну. ЕслипотребуетсяконкретныйLN2branch,новыевходы/матрицаотдельно. Bfнеперестаётвлиятьнаперераспределениепотоковтолькопотомуphi≈1:levelтакжевходитпервыйбаланс;плохуюразличимостьпроверять,необъявлятьпооднойпроизводной.

Не приниматьmaxошибокстолбцовкакспектральнуюверхнююграницу: дляE=WdJ*D использоватьeta_spec=norm(E,2)иboundF=sqrt(sum_j||E_j||²);maxcolumn—отдельныйпоказатель. РангmeanJacнебольше10ненулевойвход/9нулевойвходизgauge+scale(+независимыйgPпри0);cov-termэтимограничениемнехарактеризовать. Точныеanalyticnullпроверитьврамкахмодели,приемкапоresidual,нетискусственногополногоранга.

## Научный контракт

Публичныйprior:иззамороженногопроектногоprior.json96filemanifestизпрошлойсерии. Cf/C2/G/Hтаблицыиспользуютсякакпроектныеоценки,нетUKF/истиннойкартыQвFIM. Номинальныеanchorsберутсяизпубличныхobservations/командоднойзаранееуказаннойdevcopperтраектории: ближайшиеT2к280/30/5К,средниеполок/12сэнергобаланс. Оценить n0=Pobs−DeltaH/L и наклонN+BfvsT2поприлегающемунаблюдаемомуинтервалусрегрессией;T1сохранить. Считатьanchoruncertaintyconditional_on_T1_history;T1effectнепридумывается.Measurementwhite=.002К,driftstd=.005/sqrt3Кlinear rampунаследованный,offsetbT2/bTfкакnuisance+priorcovобщая5mK/канальная9mK,gainvar=2*.0025²/3. Основнойmean-onlycovarianceR+rank1drift,whiteinputnoiseпервоначальноветкинеучтён=>явноconditional_on_known_input_except_gain;добавочныйcov-termневыдаватькаквычисленный.

xi12=[af,a2,g,bf,n0,nT,h,T20,Tf0,bT2,bTf,gP]. Cf=(1+af)Cf0, C2=(1+a2)C20,G=exp(g)G0;bfWприTr. phi=(Trad⁴−Tf⁴)/(Trad⁴−Tr⁴);N=n0+nT*(T2−Tr)/sT+bf*(1−phi),sT=max(1,.1Tr). CfTfdot=P+Bf−Gdiff;C2T2dot=Gdiff−Bf−N. Qfixed=n0+bf+DeltaB20+hприTr;Nfixed=n0. B20=σ*.000435*(300⁴−Tr⁴),uh=B20/sqrt3. hcentral0,W;gaugeнеходитвдинамику. InitialC/Pscaleanalyticnull: [1+af,1+a2,1,bf,n0,nT,0,0,0,0,0,1+gP]. U0имеетдополнительныйgPnull.

Anchors нужнывалидные,неизprivateистины. P0=fittedn0clippedтолькодлясозданияпроектногоцентрависточник0..25.92 (записатьuncut);неподгонятьp0кпобедесигнала. Tf0изobsплюснеопределенность. ПараметрическиеboundsCfC2±.1,G.5–2,bf≥0;n0,nTсобственныеисследовательскиешириныизнаблюдаемойлокальнойрегрессии/declared conservativeSd,неизtruth.ИспользоватьproperGaussianmomentpriorsдляposteriorlocalсявнымstatusproject_diagnostic. Еслинужныеpriorn0/nTнедостаточны — dataonlyбезtargetposterior,полеmissingа не0.

Локальные3regimes,5inputsspecU0–U4. horizon=min600max60,10tau,5taus (taus0firstbranch). InitialsamplesноминальныеTr/Tf0. ДляфиксированнойhistoryPкаждые2ссslew2W/s;всеperturbвидятОДНИкоманды. Pulsea=min1W,.1max(P0,1),P0,25.92−P0длясимметричных;дляpositiveбезP0lowerbound. Приa=0inputsдубликат/invalidнеизобретать. Рассчитатьноминальнуюлокальнуюэкскурсиюmin10K,.1Tr;еслиinvalidсохранитьpartialconditionнетfakeFIM.

Прямаямодель2state solve_ivpRadau,температурныефункцииинтерполированыпринятымpositivePCHIP.Событияпереключенийexplicitpiecewiseиливходитtgrid;выходапертуры100ms3pointGauss,obs.4s,knownmissing97. ВоFIMнетtemperatureprojection/recordselection. DirectmodelдолжнапроверятьCpositive/modeldomain. Чувствительности9динамическихстолбцовcentraldelta=1e-3D_jиdelta/2,2offsetsanalytic,hzero;полныйJ12. D_jположительныеunitsnamed,initialtempD=.02K,capacity.2/sqrt12,glog2/sqrt3,bfstandard,bTsdjoint,gPsd;Nscalesproperвыше.Внерегулярнойboundaryconditionrejectслучайноклипатьperturbнельзя.

Cov=σT²I+σdrift²zz';woodburysolve/whiteningбезdenseNxN;Fisherdata=J'Sigma^-1J.Можноwhitenrank1operatorA=(I+czz')J/sigma. nuisancesотдельночерезSVDprojection.Идентифицируемостьdataonly/priorassistedразделена.Kpost=(Kprior^-1+I)^-1;калибровкинеудваиваются. hнезависим=>uQ≥uhвэтомlocalapprox. Persistnullresidual/columnsdiff/normEta2/Fbound;classifiedresolvedеслиsingular>10eta иmachinecut. global1%иpercolumn1%дляnonnegligiblewhitenedsignal;columnabsoluteepsфиксирован1e-6dimensionless;точныеanalyticzerosresidual1e-8relative.

Предлагаемыйthreshold достиженияuN=.05W,uQ=.05Wдиагностический,неphysicsacceptance;еслиuh>.05 — `unattainable_external_prior`сразу. Информациюнакоплятьпоdeliveryкаждые10с,nuisanceкорреляциисохраняются;нельзяскладыватьнезависимоужеmarginalizedmatrices. Time-to-targetfirstcross+поддержка/температурныйуход;изодногоmeanonlyFIMнет95%guarantee.

Перваяполнаяматрица:13pilot+15*(1+4*9)=555main+24finite-dirs+до560профильныхforwardcalls=1152hardcap. Профилисамыедорогиеинеобязательные;20objectivebudgetнаfitвключаетnumericalgrad. Всеinputpreparation/algebra/baselocalfilesвнеserverчисленногодедлайна;послестартаglobaldeadline75мин,main50validation15pilot10. Припилотеостальнойпрогноз2×solveCPU+serialreserveнепомещается — partialpilot,нетmain. profilefitnotconvergedявно,неподделатьинтервал.

## Сервер и допуск

Не трогать глобальнуюисториюcompute/туннели/workloadостальных. Новыйкореньjob/вывода,исходныйread-only. Nativecomputeпробоватьштатно;еслипутьневозможен — точныйseparateRUNдляsystemdfallback,непредутверждёнздесь.

ПослеSPEC/PLANapprovalсвежийbaselineerrors0дореализации. Новыйкод`tools/fisher_identifiability/{model.py,information.py,run.py,test_fisher.py,launch.py}`. Новыескриптыподготовкивходоввэтойoutputfolder.Независимыйcode/RUNточныххэшейдосервера. ДоP1обязательныйdummywatchdogtest<=15сродитель+детиоднойscope,постороннийконтрольныйпроцесснеостанавливается;фактическипрочитанныеmemory/affinity/killрезультаты. Deadlineотначалаdummytest=>75минhard,roundtripиreviewнеобнуляют. CPU<=min16,floorhalfmeasuredidlecores,floorhalf(ncpu−load1)); RAM<=min32GiB,halfMemAvailable);pilotcpu8RAM16нообщийcgroupceilingневышеhalf. Threads1,0GPU,новыйвывод2GiB/free20GiB. RuntimeMaxнаparent+killgroupchildren,guard30с,безRestart/recoveryпослеdeadline;всеcapscumulativeresume. ЛокальносохранёнendUTCпередdispatch,сервернепереопределяетприretry. Еслинетправаограничить/убитьсвоюscope — нетзапуска.

## Выходы

В `output` обязательны: prior.json,anchors.csv,observation-model.json,parameter-scales.json,designs.json,input_manifest/sourcehashes,resource-contract.json,preflight-check.json,pilot-report.json,status.json,cases/*/{sensitivities.npz,information.npz,summary.json},identifiability-map.csv,input-comparison.csv,validation/{directions,profiles}.csv,RESULTS.md,verification.json. Completed/partialиnot_run_missingвместопустыхподставныхзначений. Отдельнокаждыйinvaliddesign;спектры/uh/time-to-target/условныйT1sourceобязательны. НельзяназватьFIMmeanполнойGaussianFIM илиinverseдостигнутойточностью.
