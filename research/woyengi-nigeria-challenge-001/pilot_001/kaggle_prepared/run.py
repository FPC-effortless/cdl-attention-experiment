"""Self-contained Nigeria Challenge worker; no credentials or private source inputs."""
from __future__ import annotations
import base64
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import signal
import subprocess
import sys
import tempfile
import time
import zipfile
import zlib

JOB = {'schema': 'woyengi-nigeria-pilot-kaggle-v1', 'kernel_ref': 'eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715', 'provider_seconds': 1800, 'allocated_gpu_count': 2, 'max_allocated_gpu_seconds': 3600, 'save_reserve_seconds': 120, 'model_wall_seconds': 650, 'training': False, 'inference_only': True, 'used_device': 'cuda:0', 'sequential_models': True, 'internet': True, 'is_private': True, 'pay_to_scale_permitted': False, 'sources': {'run_baseline.py': '2983f901ef8f02838ac54f77ea50ffeb1f11962d0fc7b3e71963d4f044d2a81d', 'pilot_dev.jsonl': '60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd', 'model_pins.json': 'e3c6541995da588ba8b367a2a54d1bc15939dc407955c38838b95cd26589a39c'}, 'payload_sha256': 'cf15e55b54c8c2d07e8271633d9d1825543dac5276cb0aa2b75f90f377da0faa', 'packages': ['accelerate==1.12.0', 'bitsandbytes==0.48.2', 'huggingface-hub==0.36.0', 'safetensors==0.7.0', 'tokenizers==0.22.1', 'transformers==4.57.3'], 'models': [{'repo_id': 'Qwen/Qwen3-1.7B', 'revision': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e'}, {'repo_id': 'hypaai/Hypa-Llama3.1-8b-SFT', 'revision': '030c33bcd2f181750324395f419b6050f39a7cff'}], 'docker_image': 'gcr.io/kaggle-private-byod/python@sha256:fc720c15545eb096a510e1f085b17fc118387a007599424d953a4f327b71cacf', 'identity_sha256': '38f6e325e7151487c530c0216d43baade0eadbdb55b322c16605001af9e4e395'}
PAYLOAD_B85 = 'c-rlK+m0JYlIZ*Sirn4>#P+bMzDsH^XIEE`#`0w)d5uMPgGjQHWQoNpx-Oz9L4XI?hl4XSFJ~XTev{8)02`2A?1zOtkHi`<FhAixIdRFX%DS+dmzHdITXuJoRhf~InGum0kr9#4)`o$jyw=F|qsF5s@YfF34v%~xp5ZScj@Cjo3R<pnv~~br{$;HE%lK<&W2<rH#?e|mEB4rp+`#8@S2msP-Q7;->VBuwk(*aL-96deRa<Ijb6<73*EX-Vx1_VDEC4+jD{7@Hy-1~x8NGNiQVjVMY}~3Q!%p9gRVPkD6=9J>ej_xtJ9mQcrc5H~-Fxq7jo%%owMR0PLlvvA1;3>uV~HT1WgyZ5QSJr4x^ZV~A0KXS?rdGzxpr-H*SvjR&j7?hEWN5?&r>Ag0Q%5!vOc!EULa$Ho^`X+QBl<D^i^lT!xV>!!nX{kdb;|Pk(BP`-@%`ad!8K1oyOM2)%M1NI}c}0-R90_XJ@C~akjf#SGTV0ZSHLE?p)jJ?rvRc?{DsHc6YAHE1hn4@u~9=gE^;;uzl@QcNIFjy}z}+d-cSrD;7JmsXOwIkNmaz+Q{{SxaFwF#DX61;IpGOnnbAH4c+0;OEw-$&xLNnL~U$tZf+>QhmEXx((fg*r>L-b7(t6rur())C`iJNYW2b(8J$vx%EvMqP@z~oiCgN4?8Nl^lSD-^Q_|7e&A^KTUr65(eK!)0bVNHydi_{P(UYDB?}DxvN!O1>+?TQF1W_#hVQZ%$9`@Bl04)Wk#<pmONz_-7UGkbxveR#fkMYr1;yWd1(x^aP_(3dOzvCs2>-R(~pVYBMEM=e}a`@d~0nKuY|3v-i^aHm;w0U^6_7B_J^za|Hclqzmmj1hUw02B0(N-RJonC~ht3u^>l=W;B2E$QI53c*sScTO5F!5q{<f#pAP?&KP05BLg!~^94n^4gRy5d0xpnwQQSg3Jy<lk2#Zz9HS+!r((@Fnn-@Kg-+e;}^c#f`eS3EdCHt%kT2(9lT7fdPODBcLH^K*9h2qMJVuzwkLc@~<}p&fAfH13&D-hnw&LX70$pg&+2~$2=DY%nV8Uk?Qaq!MG2VAIosk8cF~SzuZn_^9%}}NO9?*jO3s%eRbI|k6qFdvqx*!_Pg7=SN6BA?ZcX|xi8gjXJ>m$?riUD%Wh}?O8eSXCHJl<8$dMjTy7|1N&Ec>Fr?Rr(`Df8%TTTnM~`z@1ml+LJL(CP+ynu1x}fRHq%3I6!#M>_TKqK%8b^wu>`S)`TNx>$#21mAxJafz<h~SLm`E3B%!h&#DF)JILVW-w2gy)!@pcjhQ6H)$P;6Tl@4`|75B(@HH64J8)H?{Egs&RnJ>|oH;*mRaVVw&B;t!v>eqFRB5N)UsyFNg91TDxqqSFg{5}z_!4q`kY9OSRE$Cf?kXj(6_I06Z9HsZ)_2W4?&9?mI_(&DdC904u(K9S_pAOHFnm@_GYI6=Do@vnb|CA9}6<PVg<Z%{zU{*QnCBb9ICSEAwHnaYDP)^CSUIKpy5Vj=i;B8Y3|Eq(W7L%ah8e5_9e{2u%s!24JhU?3@PNPO*2RF7IjJg@)|O`YIc*g!w2KmDw;zX~y1h+TMMxX7Xpq|MogzDW?4MW1;%r|3(IzedqFeE~~fd-|e1{X&F4e)sL)J{3T)z3CT7?SK1&Km8Ud>~Ehs(-$J1z7p<4nR1Wt&mWlJKjzX<<U1b$w5Q*N^ytTL|7-d(tvP);AZYY!0Q{&y#nW$q>Ko$S=_}uN0jZH3Q5mY$YX|VZE?XDg^a}uqfM0ao0X7(np?(lfU)4p7wa3J%1stfSxxS1w(&6;QuOiSEfxi-kCW?zJ3PJjug(%!T1MAoB64tNX`9<N!p&Ki)*SLCRPsm7s65~Emj_{LV8yFUNs2f5(<WCng8g~es3*6WZ!eOH<HulKKaa9D5q3$($&yTL~qpS2N_eEFH&$c#8^5sT_e7W&UlrO7{H1T3#bcrns!%G}$eY=&`vIh79TatF?V%pU$NxMr}k``dv`$;>2?Jv`k`!pFNF-5|YL)gy_0x}p3&|&~o7DqC4#ZY!#(C(A(KX)tn){#J1Z8wrB+rpD8{KRmr^@S_wN9UPoR~%{0xAy32wzY>>b8Y(VmZ@V6@CCNF%*V8=+go;*u(vG0w6~Oz{*F5UHM%#Jxc7rqAys7I52~;D19Sx6SmV8vI4-UZ15{jLA2*PlzKnp>x~htoeWW)3lJb(2nSG=-eq^}W{>F98v-8Z)uV)f8o96~z^LcLMHKS)=Z<%WL*k54#!hEd0x_x1H3H!nVto|;Vub9kwq!aRQP{3Y+)&<&@2U?_0%GR(=y4MSO_0j>Q)2C0MyG8H;^+43w!s)lZcr^VMmC%N$;(F5Nu7WQ34OC4TpPpVZPYv(qzM87(<MYh_uYG2;C@9W`mIlS?&;r5wek-e;n~)2vY0o1R_Rc`l-djS`-kV=2JP5qUib!64l2CoIwY@8vVkmwic6KYa<y(8qq1V{7d6mEI*0<4b=bSR=siQ;;h9g5P1w%tTbXD^X56%VFaQEh7men=fy(Ki<1(@Yy8IJMX+H<1_6sjdz1^=8^YtqRBbTXIF-wUfx&c`CF>yvv+=#vYu$gSY1tAyW|_yg+8a*N4%UQ13Mp;H!;^SqACp^44MB&%y;drN3y3oyx#-~PYpt8n@??%-)xk0<`WZo5jXGRHVw<c-%HTFM*@vvmeq%GMHE%GLr5^HEgTeG_GhH~<Pt$=K9rh|LCQ($mkxeq)bF<>S8FLDC$B+!qn`gK<POI+haz6O}gj75)brDE$6!u~j#|9p>p~{xRS{&w)<$$36PEmp!GAdoxPo>#Fkbr^xTuEBO8TFOlDWl4&LhQl46pClzx`@@4+XB{8(v>|S6!ace$#wX&kPwS=O$h`jnYSIA*k`sBl$Dnsyjpv3o|!=wlY14D)pIzkWIaw5YDa)x;m_zu7TmqJxP@g<OQjP8N{gn^6;D%Y=a>&?rppLDu^m0v#}C4Nr%wXzn!wS*SGi2V8(IMPy4{ec2PRKQkJ3i;^Azy1Y(GzmXRDfj~qiuk=Ca!2I4Ouo(dHFU{g8y-HzlMdOF8|smZ2Nmpioi>Cn(|@UyVAId`_on~7l?g9=unA9W!3EELLx1+*&mMn+Kfj79%R=|l&a4(z)@*7ym77i@qh`+MuTp6dtI3>FX=Ss?))HouMWoWbAZG}`v(EAK1s;G#(-$7QC{Ly@r?1fW7~{vLU-a=Dbo#PA{c8GUIQ<gJeldMfUVGnZPrvb|-%#msfG3>jxU2-aF88M|e0E6op)vG^X6WdyTry7hQvQ?pbqDsw#o8~1G=AN!{d|mLbIHa1Gq8^BFJT?qU&M#6?YkZ*2@y<gtYkC_0zbk?|44c<B@+-K!lmH<^nDzFHq!Q#{^~|zM;wT)hWK4D7DLcDa<4TsP(oBB(iR`9irw1Q)s5dvo|^6K6aC)0dTt|ie&ShRLpYB-Nt12;5d_FK3x=($7uvS8KNq*JZd=-4!nU+Hw@-i$$;5z(dR$+0f&l;o(!(%%H|oRIydmzZs2|{yLaCk<ZP{+i^uZ30oWPL%8`Af)$G#j(Br|FcEfOj0U)es-_CNV_Tx|ZI$2Kz`|F3SF*<ZpovpE0zW76dP1oU#upb@)3Z4L20YTKlCr%(O#i)tqx$E)i#=3V6^xt9np0OnyLqc(o!^gO4(!GXWnJUx$PV?Lf<-LkR2gk@tPp7v?lwd%;u-NOXKpQkT{JK-Q}pt9+oM$=b*Whr$3u6nNHzjqFR?Cws~i7gDLUwPB7LB$13Qk<#`8W&Xp{Jf{>V#|wpH2yi{#rCz;HGT`m-11`k+5+b@<msSO`E>&i*a8#$f%5qN2M<LOCDH?$mtqtEuAn`N5cEx8pe|7S(Cvk@JX~%&Nr&D^57=oGgmL1#v8$K>Zu^hjFz|^!JRwITCA|ol$Z;dj9q3XwfgXCGox=9kbGu4(CLNDw^}_(B)9parkql$NuiJG!SI=r*WZbF{8Ml6s=PhS5Q^eV`XNQ>m^ywi%P(42+98Q{`6QxGq?e$v`jD6s>dMW_4NBzlpF&u1Pn@eb{Y&fuBydI%}N%=rW1#PqA4qWsl_~A3wFWb@;T^AE<$sww-9!$HBt_uk!iK$9Qb_)uI0*Vb?dini-%EX5!!=w)s?P3)A_n!mA$wabLkp3g!PW&xQ`xKgvd1xldm`mM)v6Fs`0qvkmKa#^sE&vFDXD2{3=T}IqFf$|>?Aah$aME<J6gYK0NFtmvA?H*m%wbKKQz)!#O|W3R7NNk3=p}ckgbQ@<JCqWS&i65I9qO!<v~D0nd_!g6`Cud|HvNx-F;Xq&oq(+=`T$hOiVymzF;fn_p&X1cQy%7YqJjh#f6!f^*G|HOehJl9B51p9*NS#mpcZomy&;eb{3QtQ_1Y3%U@UwTgaP^^!~u2WFX{WiIPqamjjjs#;?E&DC#0X?r-N|m*SVE4uVJc5_{^GK5=5)bFNvy?CYXfO!ZUnM#nv1KlR3rK$_5h)#%mE<)BimV@O0mwewQYa8}ms#AM=A|JfIJJSpU+|!SVQY`V~FwVotj0OH#B))31?E;7^scWBRGzoxY$z`!D0^*Mj^BC`H~Mxb&Urt1jv9A$kPp@chB_)c`}~U&2ZaI8MKPgp^3-r=L!sP3f?U0(Ii$1dD&c2vGw=fT2rcO~hGe+Z)k)530e3UYjik)2~fMcyVrp*lV455@#n)Hp#R_W}76~{L@YHY?=8!ry^|*o6bBUZRZSZIy+0)baoaHY3Lu|I!f{d4<i)-`_(B;9<l~-nj69jnX35kDpcC40LYkoAwnf%(CLAFK|%0@qaFjpj<5pS96+`A@D`P#fMe?e=ns)jpeTJ%CCnF<Gb}iGE6mXK)7NQZsuOrYZ_+roUS@A_ibxdYriHgtW?o3HoG>vYNXj#FajiHz^NER-tvEYNSaB8-6QI}o=sKV<>t7OM)Cl~KcRYYz?w~F&dJ=sJq<2Zej=wF96#%blfNyw{19}e(+)$Q9!5!&E5<&f&J2qySn{tQ&Et>dv$770FR7WrFq7lL;e~5`|kT|~*;cRDvxV|_8#Q23NAoj1E17iH@Nw~PynmL(&WoymO64shUnE!SMj}yr8ht+pblu-|^gBG3MPQWU3rLNtVb#_B=S?O0pr2{&K@Ci!6Qi7Mb3?v!`NclI0nw*eu2V*Rp43$p%Ms)d9ZwUOsNI_$j7;p*Gj>3I4<|upQp5I-=Pc&&HOL7yH?I50-9mL5~MY5!Ft}d<xWlmADvIS*l2@A^3LKYMZP#8_WO4aD;mp-bcFMKO^zshvkI;z&wFNdyCr%CsOB@T7$7rplMMKt|pF#Qs0P||-Y{zClEze6KmQkKH99Fdt;t_8{TWuyZt2o>Q3{lstRS0fkQq*9FZ;}->OS+{?F1<Fq`btFyl(?#NB#(c5aqdZ}3-<UaL7uSk0k678=THT6a!I)dD>~1aMnF1>A0D6T!4-aD0bVqc905A|}x1stZaYN-)oDzKunsqb+<=Cl<PT)sw6r)Ov+I8Z)c;i3{DJ_7m6zw1;2Mc(`*I5RzL&kB4SU!B<6BC{aJgtvhn8HZA!Okrik`?V`WkoxQ368Ju`dS&ffP>X8aJ+7o^{ebnI#>X!tHv5$-MYn-`de<iF2>|)0)sqMF-skgYfw4Xxl|@3s-QN=H`Ar_8s$7M6_Qwc9h67H@ytk%#Oc}79!cY$jQCCz_O1^U;A?NEmM6#O=CY5ixdi>nb|?$R>k;&5>TuCt#0ds66u)=-k_;K`<onNIEGi`YzsVmyOU9thI1-w4<A4HYlHp}3g!thz>Eh2I@$qxpy#xi*i%Gx#Jn_*|B7|%wqU}zSI<^}ODCJ5VNza3}S>P9&k#U^xWu{PjGD!y7tp-{F$k2-cdfT|Bh;=z>D0}3^PdQv7yfs<cErc4J?gmyim}FHXXnP3LL%S}NfcByUy?KH>egWYmG*)fn4}~QVJ`4yB#aKdRfbHXdP&#b}nw+@MWke^#%0h@;ip-U&JvmIc!1te{foKRUuE@!!hxe@}q4ZPO=XaGjm4s<|cmrfhtHtZ3TUtWi2;pkSv7ZCwp2H<(o~vo*TVhtWc3LoA%M$ahLNggAmm#y6LNgX@9+Zk*^jYj{=bkE$4KjI&r^cY=yDpy8@zV)qtwE2XKHJOKzo>_Xc;jkBH_Y<otQ_wJyuh{L)o`pv39mKpOG%f&R<~yZCugf1_`KH@wG~n4SZ%3*m^N+|#u)L;jM(YRd{gGHWopE>ttMuSz#tv!fEy05NBSPy!hoQw7~xg75o2Sg_7#Jk#1uCNJs6Bs*_rp;tSa+UEv+tZf>LRDc|D{`%gSq}Ra#JfT4Fti3&}heAI-OrtZeJHV7!)v<ZehVS7>p>@H>vq(^-Mgoy<+|nEjuB7wzenoDc}z#45CyhtpRvS~>@qFK7T9TDL)?B~!)PE$b`t1;e{;U*hJCG7Qzp221W`+4Z@p9oGV6U6DI|fq{R6>38AuYi;!Yv{(V5mhhT|4Vr+>-M&5}7n2WL<~V0Hnc-m%9OLn)+3lM?oCXMOzv$J*GcZ8Yw#4k2u;s(A-<Z(Ia&OXmkkZjDVpTN)6(~5<SNhgs>_!&^75n>{DJoA))~R~#lHw8G*YuUSFgbJFo4zEM!B6|sZ~W<ZlsJlWMOET6#EBs9!gIS!uELYFaQ@_c$mbtF14iV-mY*Fb@>$P0V#RZ~37F@ivw1cF+h=exwY|j2)b^q=(=mEqx+)^qOtOkQAW0p(`}z_$i^lKVWD1zfOCo{c2%%Q&c0fq(Tore3{+=w^uvM(sC0zHstS$2U#0FiTT|tFpksD($jt&lX+-L-_vNJ0xZ~_S55olULvwSiFiH_wlZkLJ&C75N5FmV`&dxiOh$ifff&{pvnpUehU7oqCO(D7hS#kjA?qz}I)IrOY<l)6A`k|$w^F;1BeX-1e4DM<VnmZ6^ScHNGo<?Xy)l=V7^k(S5h2{1dlIztMiHR=tMAnT1Q)8GX?r`n!N?5}=KwY|hS)goeFIuu<!k>MltNcrw0AeYzyTFR4w45LJVnlIysTxBoCNz_-qw$kH;%8}0N7RgJPw+%kv#p;6u>0TckAopdjLb{#3({V9S8ViV60*_V&(W61TfEe4k6`Q!FJ3yn62S7Uf4)KoV_n(7|!I*D-92J)9Q&nx;|KUF{j5`eQr~_S%rE47@;MoKSSib}ou&Y2$4iMr1PX|0Y!WfVPbk+o#?lVYr`&`14m!LQm83cf)FB#4BSgmp-CUUHg1Ynl%WQM}pfhvGIbw|ds>_2*rE>-;5P%tMOSe<J1dDoefEv+(dlx}H_S&?ur=qc5F3(V@LRNG6OQf)7qL18c^|7eVKkF_7RB6B?1m4Wsy!SD-r;*!zX9Va@F{x4%-O8-(Y7?JhdQA7ASUA=fe-yU1ssVV;wKmH3s?J1!mH4FyO9^Jr@JG3ew%_i^ykRf;Fk&6XmnFiSZkse2|c`U%LLJT_9>BHs<;Hub--D)Uxcuf}liOB+h7vB^RI;jIxl3eXme|r)e&^Frf<@voo{tb{IiT<U@E_VWT)^tZw|FshyN&00e?}DBm%_rhlKR?=D;{0d<5uX})(V%E<g2-E_!|5y0BkL&t7VYUPS6m9<IqVn2^lOaXbG1!z`t?8?v@fCQQ3v$He#S$W{4qNAQ+ZAVKzvxKKfKcpdhNhM3(cR?ZxEj!zx^*)JNo}YTe+j@%K=$_0Vnj;f8>(KzI|>|>gNoAXqp9ZbjOB=Sr1;N##1XpfprT9r)#KcSX;fR{mTBBK?d#x1)Xp3AW(jFn^}$7ZP&Gx{cC(rX7<cH+@5|jnSNo<ZLaGl43w#&t>ijf>TiEAhYKc1BUc!QQJ+FUHTWOx)o8npr!NMW7j*iq$9Y4}>EiV>VJ=$V&XS?>$3s5>N71tQi(o08_2kX-)CE1!nP*u(gIl3@m$(&rcW>n^xEOOlNsQ?>71x)YP7=yWHR{7Kz%;5f!)`pm@~~l3lH(~*WPqj)AhCha?e$}N4$OsC@5io_pz*jTT|Z*UNih!{5~~`mPB0u|mevUx^`#j11Dy=_4#-JN3xF~=09lK54K8Tmc4NH0IPuUPE<6|Zla8^1d#VR}*&#-?NOx#jqHZJdQ9`E)LlC*Huh6p1*>}r*rD}4h5I4>{i&xF~FtwF6G(I>!R*SJ5s7T`_VH|*M!X$DZE9{#~rvj2Po0xc%$+^uBzA!=3qVp3GA*Zr>lT=6x(qd%DX^CGK9bV9roxQol|LP|@OI)(Oi1@#*)7Cz6hhBhLaWSx9jHYtBNLg_F0a|IRJj8FAU=F@pxq}3h1~v!*kH7z%A`FH}oD9)?jHdLEOyZvG(qDm@RT7Moz#K0e0m1%xw}K(1@r8XXS&Fj+zSuw=YDO}9YAz3QINPo^8ux+o(F(6HpdoQ6PzBgc4%o!3LnuPTd*Z^EAOy7N7Q(3SnouY}0l-gO-7;2$4&!Y?xdIj*e$sV)1KY=TF#Rxe{fGZR12(pSrfd>QVvxiUnaC$tkbvN^YIJTz{6a*hb2Gm#LL&+OGoUmbT66-b=~I%|L~9rH{A4~czWVve5_gR+BF1&Rgg+Q3=5lE}Gw~%m?%<Mo>IzjQ&VT&t|4HwfZtM69a^**xw-Y>dl>qJlfI9gO>>hfq1MoY2H5f|~v;!wV+x64rX(Dve`gcv(0N#*|P}#uE4b=ryRFO_^EL=8KBXI&Dt9CN<6SM_CMgL1g+X^<2I*pHxF2D+A;VAV3E!G&aK&EbrU%-e51c=~uoj>7-p?I({f*&)WG7WR!b}0rzj{sY#ePhM0Iw(0e(t9adBPo97^hLt^4HFm%>P0DxWcS&V*abZinNMi1ej>8ORqTrh?W#1)J^QBYQc7k@STw0J!c709OUKji{0;p%%C5xX2Qq)ZHl}u-QH{)wvGE!&BuGLvk?smdi)VZKb(?+Rb-HE%pT+{{#NOZ8zWo^r+7LPui+XB|)c*7iLyZEo{^}--Yx|es^lKl}FaaufBl$P5D;g%4KPmG=XWMStpRXNPH<q(}QXVCMHc1`dbwJF?Lu~u)=N#n$l4?)C@Lg~E^~sR(-GsM8-C@9vQdPaoIo0Q4KcJmgI+yl0Kq_B_P~O;RjbWTk%0&}y<J>M)D{vU6G5?uzmCm64i)SkxbaNJbr2}PtW{h<~&qn50ps$=kw9AzxqFt_RFP2R{0rl98CmTcg1ap3(4LM9a%77II0u$*)oSwW55LJvO++Gkk>?L1br}1WcERA{iPzDZV*mE%?LAQhT73}l~2zudXpjo#u06?%}{ZWXp>83k;N=@ernwDS?5(-l&H3|J7Fa#xSoS~3-pIL!!))VRzw4P&S>3O>MIn0HodSmr={Z26CV2wDGzy^(Td)3D3Bt#3*N@PQ;#awhl@_2Q^AzA#UC}-|;mqWJ`1`4VM!(Ym6taBVhT-lyW)~<XIab<}RlSO3h_x~v`LB$X@H&Bo-(Q{;5h6$NZby|3G!5?;|AK-2c)5H&f0Xr_IS!!dBcw=+z$zhb3oJJE#ihW;>Wk@#IIF@L5mf=&hL`Mm>D$te;wE0y2@E>R@#SByd+L0%cvr(1BIT=#fWuFYK6Ee>ZB~$%`$)3_k4T7;GZ}ka919P>GJ4oBnXC4KBndP<%A21CTZ8wdj%b23A#$7Z@cU&8Z#2}$z_%=2KhXNl4(j^lyp-7{QdG~=;+d<a6woAivCt)kQ?htp!8aFnN>#krTD!lSg4ihv&|L~bhcJH1%zoP#aLD96joGBIafy(@3Ol!_r&@rt#KP4fb=ap!Vvy?ekqLt55t}GFYvdBtwcbteMOg7lys_oQ&?5Fo34$$c9_r?-!y?;b9F0TvzSn&;z+H>Ad(9=E`U?c$s2#}>b1EDW(^iqF$fg#1zlD-Wh4=-pVAk?;@mWGiBSy_!M{FzMa87_G+LyYmNLQP*fk#&KRLP4wf(GaO!94+t+O`h1-w5vSUsuz%X94+!tpv_}&PS=PfXpJQHS<)8?>?H_{@4h%w3gf#nei{-x&(eF2LzOwD_sWMVSC$AfSwwnI|1Ww&(6y9kl-roT7*4<Q(4*Sb=26-dupv>WwK0}UymmoMzr@mU<y9Lx*^xJWg=HjJG}Butt=e?c<)>*<BD501KEoIdwLv<M1KBtA{T<kbix=^Zp<*R+MMGqxTu&pZuZ2jljO;RWiRVnb8R$H4$gcW_URyH6p7ED2VeXbYZrt&+Fax@8l&!`Lo)DT;+(vSKZe%?}s^yc5*H5XuZY)8nyl|W~t<u`@vm(~>yrRr;3NY7-vVR7r0Q*av0_?9GA<+rKP>}?19p%Sv*VUfWFprL#IZG4UgF+7Eq`F;DOhHmj$mZE~!y(x_VG{#$KMFj&69exqosiQvMcY0`qo<QZaX6_s_WvE)XhRVs@hCyLg{FgYO~8z0`Mm%oAzNTiE&L%BBNJ_uS#mo;q)#GlKS398(UBwBLEA3Ek|F!H&xCtU<@e8sMo9cGKo=y&=OzptelVLdNDMDS8W-J;zdx6>T-}bpzl0rsf1xW)`1)3|QV#LLf~RP-<O>LVa$d&UA<)`pdpYwnvIA<{o;CpbmVH!e%N$OwFE63<bqM>Fi2R&~61}`1C4SYlDG}zQDOecE4BEwg0X;V$Vf~km)VKCVG8xca6~=5xe%3x^wXUv_+9r(~w@CfCVFZ5o42K~zU`Fl)drdXR32;?UJ#s~ax83IYnKf}<CFswBZb*18Ln|aj7b6xDrOQzZ3E8>G<)Yi9=aZ_d+oboGuu1PP?%&UrEaPsC*VKZ#F_y-EctAG0Vcrgx6%*)H{YQOYK*+{Moo^<sN#-;(o}vDirK7=i@md1+X~3?{E~RKeUgWxk3eYCrX*nFZ6~g#EjW6Hr;3a}hh~;(-4CB`SC!e0Om5)b(?(AKnb|0PO$cPvWQcI_>jpuhCC2bdE5jvz}87boQE`$@BI;Zma7fpdA)|a3<lIqKooemXPfbRI>`K1W&qT8?Mlk}_GulJX*U+=FL6p(XM_W1VU>5HyQY1iG6HnY(~53OEbi7YP&*|-cK*UP;_8ywlS29h#{d;t#z0F%5~DaQ&Lw;m}ndBJOmKUINa(@%Tt=~s`YUpR_T(LThF5<3+NHB*49C9N^d+1A2E>t<%X%t_d?Oy&%N=Kc@H^U?HMbTXcPF`9m%Q=W9)v2`=_Yy{4$Ir<ksgly(sp72PvFH3nO*_R|eov3G3+Pmo1Wt8`8^|dhZTW#ot=lZHKnyekH{r%rvPNMK~+x0Ii|FIZN;(p-oz;LbMe>Vcm`|jX<yqZln0?cmSb)P85FyhGdg7|IW4l!j$B;LCxJhvT6G*k&HjnU#kI8b2&;QAks%}#pa`iFNT(dnxWruf+2+}_{V+TPgQKRELHaXg9+E?@2^y&kY~S9VmR6I}k6vGVEH&c;^b$_-Idl(wT4gSH0>Yp;1ndXZY6S>Fjd(d9UleuQ@st1yBtU+%#6q7^I58iH3WFIIUdUBA`wWCV-hWm>3u%2y#z*g}v#Nk9>GpHfYjjTm%Or#-<-i~V;(r5wsZ62^iWqeSr}`zV(Q{GvIy6j3IYpc8m?5?(k~@Gye*L0Bp0$Omm5XbXL+RmUBvhS2!JAO^AYS`m^y`4v-Yd<3YvuEz=M$?Z7pU&9c|k<U{Pd(_@YhLK7i^g$5^T1db1A9&Ijs#qfNrmr4FIAZ!s5Tze+TIl9z^B~N?W6pf(WnYsvbRTW0*`rDJ8803<^1HCM2pAxb^VLKeCvg+A@T)K_;NxrprslnVg4fCQ(qh;HJ^QAdj2yQU*RxkyQAJlD=yK+Jo$z`J3z05}ylu7nA+kD*%)RS3Zr^(#nxe+HFA2`QCpgwj(9#K%fA{@=y?*cREhu-i)@tc*trkwwhu7~vxP8C%uea|%xckBTRD##ZmW(>C+v0Vw)dBGUawAfHL}usK<1MU>|2c|oEP(g4iq~*J)`49G{9{shA9Gc=(MSy>25&=7gj2WI&!{d&iQkD6reN}^XZ{sfaWsNY4MSN7nxBG<XbNnxLEmfZ{4!K=68dSGMgqUX+PZMNSv`<HdiZ{W!zX#b+We=(e_%tp4th?c#QQWC_}@RLlURePd8+*8!!SYlLeIpF#ObM6_kSp#;3gHgOGO8m2?(&=y_&sq{ZRsP1~e2ueZRH2y_=Qr)wuB9s?OY51!VWy*4}opU>VlVRja8naI#_b1JU&YiADA|H?6*eVGw4uaX9c5l7L>5R1MaVu9<)Q=ea`=Tu}TOu8`SyzybvFefKJkb8#&2-R|bKee*8E9N%p1*E8_hKQ3Ax69Tq%ZFgsLx1KAMhq|+UW&i34fbHR-@-Q+69*+y*w)s2*fu~QtM0Tb@K$7FpXt=PpL^XSu@E?bXG(nuAFLFpjStkhV`GP>lu$S<o7%v8?QMI~g!%k%#IR}M&`E?B@t<KZBo)+5_|EOF2$0p-;P#%F$y1)Vdip6eYM{C`qwP%RcbJ%{vW*XCV1uPe6MF3FG2-b6wJ_W?FqWHUJ<)~8iYV-m7_2qCQN9b6gfJSsOl8xeE)Z#>6dZ-=X^14VO<uC>5&wK_5^2(E=2sb`HF6vaGxoKks-P2{nZ<_*PHcFh8?}L_9M{8IHg?_6|0>p?p4HXf~flQ^!3~>5=HMFdQAp5euh~H-LD@4nTmP#d0Xj31i{w8ZD<H2(4mb^N#ZH79taa}r-;5he*?}Dn>8mLKB8%Z~e%ru570+kZQm1bmQVklPEd;&a7<@2)+1@H}5E@E3jqPG&*aCI<U-0vU2vJ2G@#54Gv=NJZe2+xlJA!<LjzVZ94Q$Wj((MW2zWuPS%_B1f`QD1KF?VDa=ApnW{2r9VVpt`iTG>fR?;{Fgy=?z<hLDaDBdZVwNZ~;>ssg!E~a~GOzV8~pUlXsP)!l;V}zq<~V#L$g~GVb&bFmoP8xjo|svOxlE1~v{6-qO?*hsXFa#fOA%GHk05#jj5@r{Do?Y^f6s2UyZku=po&cjGERZIF(IrC}86Vk?JmFos5OM+&`>PE^BUbrF!p*dm%}fwDMgTBNm}Ba(t(1AriLU|+aC2f^Hj)}L{Ao*$&ct6R?z4ZA!jk9IgUw&vkFm6_}Cn{B6~??po#J~SqmB7&8DX#m^Rs9_j6*kz?_47@v}=f`G~Hm4lV_xTyYu*5n5_d!F$M2xhx%#8w|i0yLsk8vo7N&qE;YR<~E&K)va!i6WqN%`4zxZnQ9^^IG?ZX$<VYV#to0kCl8V~q8SW8@=#VnI1x7&QWSIR$}tm&qO|kC+Iwj8$rrwDGEyXZz49dW;Mf#Wdlb@=LGRu_wD#JFCJ!N&-45w)R+)6B71gjaDB1;tZrKr^M6+^4DY(<wY<^n1%#}!FRA<)*Ga!hIE{oMQ52P)Px_MB=L^cZWH;YHl)1vg4HwG-hqjr4YpqAT#!I8pCG^R7CN6U>}xT@)&>8?GI>qxzWO9_L&cU(U221r`6sB;M=E?w`q$f-%hY$IhuaQnPa7f7w2=6b?5dnHmLeAw7EU6*O1|m@!!{*kg~fupQ7iNUb_rBFPoYR(rYg}DKCrqAwYHFsOqs)jjV<D&tW5Q0g0}}Lc4>zW2?<<(Q;+~LH&IsaHHNqhWltNla>I%O`|c)iLQ$i{>6I~>7F)Qy=#`r)ndw7QR1nH=Vis+nRbIHE!$)h4csNSQhiuttg+>6h3#5jbF?giWCYCLEnC!L>sCvp87h2_<WH>UrZ!UoVFrO~l2H3EMJ9Bi*Yi`%k6cmhGzVuU@n*qr68{-fZA3z2zuWRMkT`!6HHS2j0HM-Hn@6=2I7e+ULf#f3aI#eT1f{;l2TPIt|x@DVCa?sKypjHS!dXr;DHk{a7Ib%-Z^)P#ZP+;uM3tU0M1OzFPt$uX>qX*aDx!rnj``#VcP9-ha$cAX?DG(ayA~k}B#)wJOFt#it4Yb{cV;2U8X@ttXMJ55=W%Z<^fH&?Eo+L&NPT1-GbJ0MB1EP~6x1iCn44oEwLPoVAu%HK$7Dl@t2Egws6(hU{&r6b9uI%{%`cZ<M3gQi_E;LBAUICT8jprnh1(NNUxJeShV-@yc%h@mr+4}*ThEf<K8AT0D{s7~E_n-O7rTaBeNTFE>FU>?3PahK}_|8TgY``D!@Zp_@4F-vcBf79HOC?<dy>bNh7v-2XV!qAhXtYp)bOcJq^PdgsGZm#<QMH)UW>&r$m3NN~@d2aNmm`IFqtW_HmMypA;%QRiXVn_^5Nfju&jzLCh7nhMjVbSD505itwXI-a6i!ouj3~n%6d#Q7uf6;k69T`{8y!~8TqnP@DOd{~Y)xx_O+j3n6SrFDiHN3VSS!j+MJ<9ImDK-olW7CEVCH3Tv3a&OLsK*Gz*mQx$JtA*S2l^|s8oYy>2PD4H1z^9#Bm_o*K;i!ylkPJZUHi8v89%tM6+$Ep<3TS*W(z9c2Kd<9JQWJuk6O4AXUw7U9&Z;cL%37t#=+8gUXf8f)UFwu4lt!@E!%DoDdEja!%&8)}~jx&!8kKG9PQU!X0EctJ@TtG=HYCW?s1P=+^T1f;1!+YiWx#70tu_Z3*lagF0FZkS%i*Xrpc>=NS}aSZKY|A4&JY4&gKUfKQ4xMgCMjWnYV`R%$aWQi9kplYpCio@H&$z~bhSO^45QhhUgnyeh(|lk|nPum{_46{eD%%7C=3vGAzV)}X~?Wvtc&3j}!vETi%K+L$jjqe*Ixh`HPvZV<+D648odw~zlOq_Wymq<4`xAzluTwCB+L5EhaG1K4<416N=MtCR)CY#Jg=avcJ5r5)oXEy~mXK{^+790pPw9)}!uz@N~i)T%*p2VWef6n4xDf66wg%tz8+31lVrXz;`xD?!)%mEQ^jJLR?&NX5AouE^oK+vzY{%%Wd`NI$fg=$NKh4|pn*XTmKqZ4PMu<(!c1;cV$4uD~8BsAdMvLOwUpTzh??CemR=VY~={;z-yC76)Q3EQtV??K)LH4Q8&dGip!<K$x{y`$HTc;b)uE{En1$Ba~5>3%k;EL;5xd3;|V!$>?p89mV}-dAoVE_Pj!J)Yv!~!T^Ms9^Rg`j3KV1D(lB+tAfqFg2l-ggpB2m2NBIOYzB#*+k1l4D%hkcC|3r)O<O4d${9911LiQ~a%|hCj*w+-He74_#fM@B8NENGhp2YiTdTAU)3hzneL7hzfPo1|%PGw`Db?nPo6KkxZJpYVjx#&0ov>hzI}v7-j7Bt*g`rGG7{^k##1^TR7xdg1J&b@h*7YmAS0;%x0_dcqp{Bx@@aOu4ZXA{XqujH5b$m*%Ok-BJEE+yc=ba9Ci(*LkGk4}|sFaS`@m?NPEWs8OJ(^f7J6`2a6+(cB#PYMzyC|xp-y$TdfF3C<pg)$tTBZ4}q|T&8H8s{&U2!>&Hfi@}nrAO29TYq4LtChSIX_T5iBShHA@8*;643S1X(~67BMd@0_heQD)8lfD6Z?t`n8%33L#}+)cswueBP=RI6s)f&Q;re16=Tg+S}9qMq)%?Axq1d&l8WV(wG)h#US-r{<pm?$*RZD*84}*MoS|46DYPqNd&V_R&mvhhA~lkDAeCD~*e|XID`(g3840h?PPP4y-vQg|!%xQzGy5~2fkIJsMyb8^R$AN~kD8*Sevp7li=_HVi(aNuM(dVoIkxsW!Pv+1u>8?P5H*zl*oE~KBdqVVe)rLh)(3a)+`Ie!Z4x;!d|So>l9g>lDu({c#6z)n^P?O0u0Lpf{K5TqAAETI=Iz$a58l6X_Z>c(Izac3gR7~2XWY4hu+uji=*KwNR>$~>-5-9^pngWUH$Xw0IPxHW=B0a1z#I6!;YKa_Sh^m18rG_hAMPhUs(Z%NfAgbT*MSzu{_emG#Uk-j5VYxF6Pg)M+-KbU@FUTMVQ$OLK*$(voW%3%wv8jj2?npl9jfu4yjqkELp&K}+xRwlglz3w&KLQ9w!2&VnZTK^vv|%xzJ=l)=z<d{UhFj#k+o^8nqE2?>>AP;C4i7VKrB!ky*n-)tQ5x^8rH)drRF%Xv7uW5An=6%ZV<rr0#WejFdlRURvtgXl)AFB&Df@8Y{$*CD4tj539AzGhv>T5W*=K30W@f5ebEi-*%JAdbT4=Yks$nJ*oymjxF2ObfL@u0nIzykL+K~v@d;C%md9_!f=Q%++F<Vu`)Z1(Z%MBQaxLx;qnf4Lb7`bt*e*v%RleV7!#<-A+vGvs=vY}c*9eqH*t3dDz&{=)UV|wm?!q|bS}<b5^0U=DaP+dYADg1rlQ?(}IrB~s-jqosy?gJ~>FGm07eh<O4cJ;;_njMfvT&0|tuEe4mjQml?Z9#$k%wu1^FM-4=)Hdp-C9tJk(|q6N>A{9EKl*8K^}{?TQHyH%Px$W9|fk0<!ZdqPuh7J%o}-Z91k^CD6h*-x(!{drc2qDWj>^+sPiG0eLslrAb}STFlM!$nWXeeL5nWA6tZtRshyL^;6w&I<0Fh(zy6#aw$x}}sav3}gK4(fo|i2i2U<SRCIl$16*Bj-MGy&6Ln3;tivqWqLcIcSuFr0_n#T|n8`XeFx+s7Sgg%f%XEM}Zt?e)sH?E2EFMQT$gBa*RN6@v7S8!{U=%p(Uy)Q36WjO4)rHOVnIJ^c_g|Vw51GK?4hiVvvlgf1v&#~hc9s6-9+{eUG9xMC2Rqw1Wqo$D|+92n1Iy6n6>B@MIY2Y*cSz#TS_|G05lj}{;0hICZGHT%-5zC&ul`2sKN`fScTWG3`aVPGmbjJ0xVpZO<;cyl#%|>Eskp(4kBCLV(5ADU265N*kv@4;0;4TvTy`CLOqfLb7&Va$GvtuVzE$<Rx9-q2;V*tn~KtE&5r4H*{U;;!Cd<rL9@wB&i%htJZK69}k?ADT2_KRC1)7d;@SP>?4U~aZar6y176~V{`&I9oiWmcO4t`uAl2431l+ILvq!9?=)^1e<Nr@m<OJCdrIJ`xyMwWTW@FywkF<XS^H!pG0>l+wt%=Q9pEfOzBBZ@H*jA&XdMI7Mg9v;yI7A-62C@OoaJg5u7JH>rMm7ekw}qa3Sqg-R_3#ZslbFc;34h-qBEwF}FrKBR!g=xd9hws35kuzBn5Vpr0as7)roi8OXi9>F~5v?y(rf&?d*K<2z7XzP1w@2{R!?@fQNn*Q3<qNPG{yEC6~u#sACsK?SXywBd7X#ku>!hDF-(L1K2H5}EUi{~;C?SF9H&jd&jj%`Auv*E(~ziU=X<kPtH9t;t>2~bs$LQAz6@<|1a-^Y`=4DR}(i>s}=S*N+VWr_#Y^}7MDHZ0>$JW$M*ff>OJXbHsi2n`QIMbSMN=ERn=SkDRWP0|ABx-<h=1ic_jih-p(eR`)40!9c*0WI)8m(G`{g?XTJ_w_2?4T5+S0*YqaVB?DmPqEx=xEZ>{xC9F=qBR}x#qL!NdU-P9Cu42|tWD>Q>=hfb@L`_t4~nEbqmkT7t6i<JcEMrWlxS#2yY-y+_6*qR>Xt4;2j%sYB^e*dSFFJLBp#@<1*=?u5diH;D_gr~G>w)HpM=>dt4dy49?TS@v#3Bjh0#_KJ;UhSx<w3>lGrTwu^BM)$HgrZdC90-o>Cx9FXIt39Y#fO3o;KC&!k|Z(+)uQCu0DG&XS>s{iHM;8AaBS6`2uF*xzRIB;DR-k1VHpa&@zU39?Ow@l`#xcOLvOrNHC$!vi)n=3-T}-OY+VY39O0nj&c9X`B6o0$-ZhS<<F4TLz<?UWhzOam{ses+IZrlO@;oo#DzFLpuuSl=z=n?i=|7D-J9wXtix<VPJdep|KfdI)#4VQ5{8j=wOr8UH5Ir^XJ8O8_9@5^=QDFdf2i<p{71etMjlo$x@&C>wvzCj_!_j|D5Ii63Ve2H(j5Pk)8a*T<DJLM9qp*lI&mZD69D_I~hafN_^{7goi*zMrc?kIVg>+6P)MkCz(QEP{=-y6;D>JQW!=YXFKl-HN<FcCkf7H&x??s#5rY4jz-?3pl%(aN*Z|jhytiri%N0?<wc&)g-vY7@$=&u<82x;e!kMl9k4L~y=Q*wtwO(xaew3%Xk$-t!p66)rS$^XXCqGBRs?zxD16#2!C;~356QIXWXuz0+`P%}4_iIVIY1sCZXP#c$^lxOx;%5_{L`8RH}jIueUrL#k}p`Hf)<v|(pvo_USORrbQ@0-TNHX(L|FV*SQ6Rx_b5kb&Run$I37%bOYZz=6jU%RBNcAw6@e#+<4)g(0eZxWFm9Ox%(<FQb;*(RHHh$fvESu^sgUaxvb_`#Q5Cx3$zj`(#M1{BOY50u-k8M%=s-#ZEM#Y}8-D<LFWclu`3$1el`nTRP8(Htn_^txGU?<b5qzIf5?!jKGsA;80|iY1Ul!t;;h~8vB7vxaC|}<?X>FG5?LY}FN^Fq|Fw|+<N)DsuR=p5h-?S(^ds@MA_LwvYLA&ow_(BBN>c~!CY2m149ImdYdYj}L`mJ69^`chrip<0kyKQ8PQRY|GtRm{t!d04<IknV9wAC5q=Q7Ba=XA~m*A8Ybg#+b_{=K-_hsB9+itHwy$0RJQ$S0v5!vh!|GfSc?U5o)h)c|&*<U|&PgGL1sCc3#PDyb=7Bj;q<OkMpe{JSx|2aAh?Q)XfPw0YHT)&`noUYWfGN<)g~j~gipQjC_!$2o96()>ZKA+2`@)k~b23a2QmRPC*|Si;psNqjZ4CnqeO6m1Ul)r1eV#^xqS25a){z<pq<+6fB4dIb;6aMG`KYc8>SbrPPL9A9Ld6Ch{)kwy1rhCZkFbG`*F$9U(JPFaJ4YCwBF+$<5s!K|HFQ4iFNoi$Muk#d|{k91&nRvrj+;Et+S)56N_Dd{f*Y^LNk8%j$ff{!JIh#IcYh^%%`+5x5`ZtqyF0m~_PcD^2JmtuE~+ILbj6i;QT0nHj~=%ATH6MZ+%XJg3rq82Jxx>7=}7j5%B&KzUR#c3bw+KkDbk`-di?dGB~3x;B@TETl9sELs-R06%kfoc!S(V!Kvt;fd=a?Pl%qssy;|L~zRN@^8yA?HuzMj#6?ERq{vN8g2+qOf9n4ZYf62$aghM6R)`nHi+@6Qn`WL6lWiTeU7I)+ue0%`F|9nFmBj_y)SRvp#i4H6At{=o+PxV10ciAP^mG*`}K`RRoHBIFufS^s(NfW4hB5)>#cjK{rNezqvkNo0+fdfu8EaG@vYMz<vUOt*;*!)OB2H4^|rXyhUT?=vrnDBFTtM96AI*2Y`~r0~oe#q5>i|+UA)gi*vIltz|i?rS`?;H<Edwh`s={GsGisvMaHHwQ22iP)O*FV_M2=c}@$z5@`dx$vXwUDU|N0N=_}e=?__F@$9x!=%F@L!h*FmdlzpzUmK}AqqO#6*VJLo6Yy^h8eea;$m62bqD)jOinO;Zo?qbm!-K88%}tv$NnGdA%Npa{MW=2x^q!{zLdm3Vd3emSq-S7eIc20CzVH?EJCVimU~}Jjo?5XP13Mrw40<8nph5#z?Jmr=f(rlgifBK}qA-gSi%W3JY-1?2Fu$e2ChV0mN=YwmOc$KhT4}NlPME6arw+0iuXIGsgWQ;+;7gMOM76XGCKgMgesL3o!DGx2zs)WAI*(kXO-D~hMIxtytz||>*m=6ef;8<-L9|*1;55CK?e}e@AmTJSLHwQ)`I*_Jm??wNY~OW92X`7LaEv2Q_W`tF3pvP{J~yt1y#%-6AJQ9;S5YT)Nia2AEhp%-TI+UI%v92nx(*2FjSU{B4dX8Wn>Xc+nkoDTAAR`Y{o4;7oB~CA0Gv{)bV@#}U@;ZSDdjfIiPI^?nLIYgN&Ym*+RqR7=j4gr)T`O%sZ}j+;=14*mrZ>_j>jfyP5_x3*m6*`TTk62xoOrcFXg&%Sw`>cdd~lQ-R^SHLwi<Z`IFXMo9ymfPu+LwsVhsaCG8b`ax*Zf8>tUvoz}l5<uf#Jc25DoF3eRmF~{)M_U68wHjHvM>H>6g80BxR>2Qkm^@{wBvl<2g^BV$~rYbpFYw=)g&`1zQoNd!&M{Lf>jz~f&hrIr49Buf(Nu$C_9zL_2@F-P-7Lm;Qxtu)Y@{-GPM$snaS~_7I?k#KUCmx~YgIN~cPuW8Lq`;TiqJOsFF02V?=rbyg-gX_VwCQ@jUJ)u$%+^vBX<v@tp_G;fsUpmIAt*6uO0ZRQYGa_6-!xBaIco&XGP@O+)NQJPW>WHas=;_19vzJv8^^!7Y(9{TN~@ikhbvt%?BtwjaK`W0O<mjpE)gIERd^YA1~ZGItMA$jgi{BtSvYTQT$3B!<7c~@&r@_wrMWOpTgXz+k@1+48e(Q-vAem^S5E{x@yx_D?<R37zWciwzWJ(iVVz$hXXDPv7K=!8tEGq><NI1fn)SUSCnE^0K+T0IH)Alw&>YGHmr(|R*J<l#<Jm0ZNw3qeq0^C>6*W{26tX6F3p3tQOO~rYKHJ}&r~B60mX1MN#beA@xJ5nL-#v|{3^CEOOfoJ&C)AL=Q=;%h6R=jwiC1(GvXQB#*^^v?%JGebj^J_=1ztYa2fuC%2T-7fmt*>|Ni?FKxKZ2+26<OoUU6#K0Mx|?59q^sdG*n&C_sv9+jZ1C?<YRUB$3^|Ab81uRRXF$x09MxtFP-C*EEbkFSn1OsT%vuc7o9)|K3<ivcYKLLc?Fz>n3|3J<NtqKefhf-JEPR^(w*Nsx2s5ZEPiRr)iSXH~e5+GkNJ7@CLR)QGn4jX!NX$LfmMxl=i5qAs*$Hj+trZ)6s)kPeVS#SAu%mqPPmsc5)ePPxqWC#ilp2pkG0O!8%Tu_urgH%qCr2ZxJEoh>Qsx^0%pKk9?<7mr3$t$%k{~NOgv8i#K&>sxXReZeK;`basWbml{Q?hWeUG3;1M_w19=25e4az%kgI!2`JBPIdLFoF0`2j35LuboU#k{V9AJ2{j3PSQWy0lB3{s&vs+LymraNaQgrHNZi;ApNMH^zqD(zeog_xvC#4}R6J5q$m0ESitJO2OemtLPA&MOU(*)!ZCeRs(fehgX4{v?&(Zf3PEuE-nFTrLlh#Hwvfx9VOLoF$awgzjoTYP^;4gVxVkbCItT)m9Ht0wJ0hR$76+Y-$l0m9HV99aU{upq;?2Y26jc>Df)^@_$%amnK@k0l6ZBpDo*WlwKU2zp<yF#gu8A%DnC-+nT}1+rcqjrD4cCP(F#v&)lCUCabu^6#;^gU*r+)On8cF@ahIRm?bZf}#W0^G3az!EJ=eG_q-Y_wK!W6$eZ+4nXWVM7YHRGCkBEa*=yMFi1vKaiY9>M9~S<VQ0mzJa0dlFfAfZGxKr|oTfOmRAh|L&Z)yXq!$ELmdj_>j-clSZ4g**8F8?FJVVZ9=LXS2QarOtqs#&+b!3f!-GDxjTDBcs9UCbw8SLzw<q$fkbotR3mKP9nC1G~VK*^TtrPI0UGnVJ&l_u{{OnX^6l$xE2r>fqn=rWXwOhXh3)%xgtw84IG|KV-At7pBUAE+LOvF))@$U0>gvm9IL2nKhyyz?+j!xjn7Dcwi6kMvRscHUG@GnF%ytCl5~n%3vavW4@D=3>&h5@d=lWoc=ey#a+p!PuqlMsH&#3QX%2;XOkXUd^d#fr;^=q02mAl%s_**bXsetjQ3Tjy@ZYFl^!E(+7JJ4hu#2Xv`8Ox@JzCkn1TuCcOssx5aFvv-XQT@!266eoYfd77lax?a4Ww*E36EwvJKgMYbTJ>?;veX6?|UFf$uZIX>^fB#PDWHY#E}`hW!5H%2&K!dfl5b*+`IVtjmZ<gY#dU;iH!j^9-'

START = time.monotonic()
ROOT = Path("/kaggle/working/nigeria_pilot_001")
DEADLINE = START + JOB["provider_seconds"] - JOB["save_reserve_seconds"]
OWNED = {}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_json(path, value):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


def process_snapshot():
    table = {}
    for p in Path("/proc").iterdir():
        if not p.name.isdigit():
            continue
        try:
            tail = (p / "stat").read_text().rsplit(")", 1)[1].split()
            table[int(p.name)] = (int(tail[1]), tail[19], tail[0])
        except (OSError, ValueError, IndexError):
            pass
    return table


def track_descendants():
    table = process_snapshot()
    changed = True
    while changed:
        changed = False
        for pid, (parent, birth, state) in table.items():
            if pid not in OWNED and parent in OWNED and table.get(parent, (None,))[1:2] == (OWNED[parent],):
                OWNED[pid] = birth
                changed = True
    return table


def cleanup_owned():
    # run_baseline creates a separate worker session: track PIDs/start times,
    # rather than assuming one process-group kill reaches every descendant.
    for sig, grace in ((signal.SIGTERM, 1.0), (signal.SIGKILL, 4.0)):
        end = time.monotonic() + grace
        while True:
            table = track_descendants()
            live = [(pid, birth) for pid, birth in OWNED.items()
                    if table.get(pid, (None, None, None))[1:] == (birth, "R")
                    or (pid in table and table[pid][1] == birth and table[pid][2] not in ("Z", "X"))]
            if not live:
                OWNED.clear()
                return True
            for pid, birth in reversed(live):
                try:
                    if process_snapshot().get(pid, (None, None))[1] == birth:
                        os.kill(pid, sig)
                except ProcessLookupError:
                    pass
            if time.monotonic() >= end:
                break
            time.sleep(0.1)
    table = process_snapshot()
    remaining = [pid for pid, birth in OWNED.items()
                 if pid in table and table[pid][1] == birth and table[pid][2] not in ("Z", "X")]
    if not remaining:
        OWNED.clear()
    return not remaining


def run_bounded(command, cwd, env, logfile, seconds):
    if time.monotonic() >= DEADLINE:
        return {"started": False, "reason": "outer_deadline"}
    started = time.monotonic()
    process = None
    timed_out = False
    with logfile.open("x", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(command, cwd=cwd, env=env, stdout=log,
                                       stderr=subprocess.STDOUT, start_new_session=True)
            table = process_snapshot()
            if process.pid not in table:
                process.wait(timeout=5)
            else:
                OWNED[process.pid] = table[process.pid][1]
            while process.poll() is None:
                track_descendants()
                if time.monotonic() >= min(started + seconds, DEADLINE):
                    timed_out = True
                    break
                time.sleep(0.2)
        finally:
            clean = cleanup_owned()
            if process is not None:
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    clean = False
    return {"started": True, "exit_code": None if process is None else process.returncode,
            "timed_out": timed_out, "cleanup_complete": clean,
            "elapsed_seconds": time.monotonic() - started}


def envelope():
    items = []
    for p in sorted(ROOT.rglob("*")):
        if not p.is_file() or p.is_symlink() or p.name in ("OUTPUT_MANIFEST.json", "evidence.zip") or p.name.endswith(".tmp"):
            continue
        raw = p.read_bytes()
        items.append({"path": str(p.relative_to(ROOT)), "bytes": len(raw), "sha256": digest(raw)})
    write_json(ROOT / "OUTPUT_MANIFEST.json", {"schema": "nigeria-pilot-output-v1", "files": items})
    temporary = ROOT / "evidence.zip.tmp"
    with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
        for item in items:
            archive.write(ROOT / item["path"], item["path"])
        archive.write(ROOT / "OUTPUT_MANIFEST.json", "OUTPUT_MANIFEST.json")
    os.replace(temporary, ROOT / "evidence.zip")


def stop_signal(signum, frame):
    raise InterruptedError("Provider termination signal")


def main():
    ROOT.mkdir(parents=True, exist_ok=False)
    signal.signal(signal.SIGTERM, stop_signal)
    signal.signal(signal.SIGINT, stop_signal)
    write_json(ROOT / "JOB.json", JOB)
    payload = zlib.decompress(base64.b85decode(PAYLOAD_B85))
    if digest(payload) != JOB["payload_sha256"]:
        raise ValueError("Embedded payload hash mismatch")
    files = json.loads(payload)
    if set(files) != set(JOB["sources"]) or set(files) != {"run_baseline.py", "pilot_dev.jsonl", "model_pins.json"}:
        raise ValueError("Embedded source allowlist mismatch")
    source = ROOT / "sources"
    source.mkdir()
    for name, text in files.items():
        raw = text.encode("utf-8")
        if digest(raw) != JOB["sources"][name]:
            raise ValueError("Embedded source hash mismatch")
        (source / name).write_bytes(raw)
    status = {"schema": "nigeria-pilot-execution-v1", "training": False, "status": "RUNNING",
              "models": [], "elapsed_seconds": 0.0}
    write_json(ROOT / "execution.json", status)
    # Scratch caches/dependencies are intentionally outside captured outputs.
    with tempfile.TemporaryDirectory(prefix="nigeria-pilot-") as temporary:
        scratch = Path(temporary)
        deps = scratch / "packages"
        keep = {"PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "CUDA_HOME", "SSL_CERT_FILE",
                "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"}
        env = {key: value for key, value in os.environ.items() if key in keep}
        env.update(PYTHONPATH=str(deps), PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                   HF_HOME=str(scratch / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                   HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                   HF_HUB_DOWNLOAD_TIMEOUT="30", HF_HUB_ETAG_TIMEOUT="30",
                   PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1",
                   TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        import torch
        runtime = {"python": sys.version, "platform": platform.platform(),
                   "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
                   "gpu_count": torch.cuda.device_count(),
                   "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
                   "used_device": "cuda:0", "second_allocated_gpu_used": False,
                   "quantization": "NF4", "compute_dtype": "float16",
                   "source_hashes": JOB["sources"], "dependencies_requested": JOB["packages"]}
        write_json(ROOT / "host_environment.json", runtime)
        if runtime["gpu_count"] != 2 or not all("T4" in n for n in runtime["gpus"]):
            raise RuntimeError("Exact two-T4 allocation required; no CPU fallback")
        command = [sys.executable, "-m", "pip", "--isolated", "install", "--no-input",
                   "--no-deps", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
                   "--target", str(deps), *JOB["packages"]]
        install = run_bounded(command, source, env, ROOT / "dependency_install.log", 300)
        write_json(ROOT / "dependency_install.json", install)
        if install.get("exit_code") != 0 or not install.get("cleanup_complete"):
            raise RuntimeError("Pinned dependency bootstrap failed or timed out")
        installed = {d.metadata["Name"]: d.version for d in importlib.metadata.distributions(path=[str(deps)])}
        write_json(ROOT / "target_package_versions.json", installed)
        for entry in JOB["models"]:
            # Keep the original per-model budget; do not silently shorten a panel.
            if DEADLINE - time.monotonic() < JOB["model_wall_seconds"] + 20:
                status["models"].append({"model": entry["repo_id"], "revision": entry["revision"],
                                         "started": False, "reason": "insufficient_remaining_time"})
                continue
            slug = "qwen3_1_7b" if entry["repo_id"].startswith("Qwen/") else "hypa_llama3_1_8b"
            command = [sys.executable, str(source / "run_baseline.py"),
                       "--model", entry["repo_id"], "--revision", entry["revision"],
                       "--dataset", str(source / "pilot_dev.jsonl"),
                       "--dataset-sha256", JOB["sources"]["pilot_dev.jsonl"],
                       "--output-dir", str(ROOT / slug),
                       "--allow-download", "--device", "cuda:0", "--dtype", "float16",
                       "--quantization", "bnb4", "--max-examples", "48",
                       "--max-input-tokens", "1024", "--max-new-tokens", "8",
                       "--max-total-input-tokens", "49152", "--max-total-new-tokens", "384",
                       "--max-wall-seconds", str(JOB["model_wall_seconds"]),
                       "--max-errors", "3", "--seed", "20261206"]
            result = run_bounded(command, source, env, ROOT / (slug + "_supervisor.log"),
                                 JOB["model_wall_seconds"] + 20)
            result.update(model=entry["repo_id"], revision=entry["revision"])
            status["models"].append(result)
            status["elapsed_seconds"] = time.monotonic() - START
            write_json(ROOT / "execution.json", status)
            envelope()
            if not result.get("cleanup_complete"):
                raise RuntimeError("Owned worker cleanup incomplete; refusing next model")
        status["status"] = "COMPLETE" if len(status["models"]) == 2 and all(
            r.get("started") and r.get("exit_code") == 0 and not r.get("timed_out") and r.get("cleanup_complete")
            for r in status["models"]) else "INCOMPLETE"
        status["elapsed_seconds"] = time.monotonic() - START
        write_json(ROOT / "execution.json", status)
        envelope()
        print(json.dumps(status), flush=True)
        return 0 if status["status"] == "COMPLETE" else 3


if __name__ == "__main__":
    exit_code = 4
    try:
        exit_code = main()
    except BaseException as error:
        clean = cleanup_owned()
        if ROOT.is_dir():
            # No credential variables are forwarded, and provider exceptions are
            # represented by type only; model logs remain in their scoped outputs.
            write_json(ROOT / "host_error.json", {"error_type": type(error).__name__,
                       "cleanup_complete": clean, "elapsed_seconds": time.monotonic() - START})
            envelope()
        print(json.dumps({"status": "FAILED_OR_INTERRUPTED", "error_type": type(error).__name__,
                          "cleanup_complete": clean}), flush=True)
    raise SystemExit(exit_code)

