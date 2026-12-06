import marimo

__generated_with = "0.26.0"
app = marimo.App(width="full", app_title="Nigeria Challenge — interactive baseline pilot")


@app.cell
def _():
    import marimo as mo
    return (mo,)


@app.cell(hide_code=True)
def _():
    """Foreground-only helpers embedded verbatim into the public marimo notebook."""
    import base64
    from datetime import datetime, timezone
    import hashlib
    import importlib.metadata
    import importlib.util
    import json
    import os
    from pathlib import Path
    import platform
    import re
    import shutil
    import signal
    import subprocess
    import sys
    import tempfile
    import time
    import zipfile
    import zlib


    class PilotRuntime:
        OUTPUT_NAME = "nigeria_molab_pilot_001"
        PAYLOAD_B85 = "c-rlK+m0JYlIXAG_AVgO!>0N!slA*%y4o7cmzCr-7TpaZ$x4zX7OUvGh@u1m9$+61&dk1?een8CK8pctKzgws7WO<6Yrw$#g#YBkC9^8)!fuk?lI?EG?ryRwGcqzWA~GW~BJ$bVC~%b59=m?jd=v%#+Wy+Xp)bTU{3XQUTBycB+jS1t_TkGvPn3Tde{HXCHm}?`Tx(>-9=nkn_+0MFhO@P^)9qf}>vp?x<7&6JD|<U?Q*CeTsc!Gu#?{WIbas^mpf6)Zt@NZ9sq`_U7f;8EA%BXETh(OP9k{XT#!09mEONkagvNIJP7vOdNhG~{?;o!5yQ8%BScY<>VimUGw{&DI5yZ0$L|P!qy}(yD?riSi!>x_&%`4m2u5Ij?x6d0HfH;VyS5@qJibNbhAKFgV$4<`+WQ@?WZg#sWirU?Q>JE9B;xJM8mf=)S*I+u9(!KmH{8_)}$&uV{ZmwVLtUtK(aPHJ?Y;Sb8w>w>DtG9V|^UChV_SVk!wcXy%=C#h=#_mRM`<lGc?e&(QIu9{eaOw!#*FJSup|e|in_D|qkDa<=u``>xL;vW|Uu&$5T`!2+j(SWi=m8HtJ6xklgzCM}9gVzX{jv01=q60m`o_k_y7K$j$eJhpej@vd3Y&)!v<L;;3&MzkB<!koKMa!b33aG^ETbV6iq(_2t)9qkOwT_}R1`BM9j@IByg2ZM^c^v9BjHF#bb_Qmh=mk=>3Q%j=!vm({aC~U8H;WZ#o`|}x0~YOKurbEQebLqiB6bA0~OgNuL&i)gQoZdA5A2_Q-UUq3N(Zt#KQHvUgEfZU&QiB16#yW1{xxV-whVfEVuYi)SvDkaJxjC2Zw9_u(d@G|6yx~|88&Uzq^NPM>G>1<#E^PMW}izRDM@k&&FXe8prhDx*ttcNX?HDFLuYCTIU9Z8AkyCgGp07P#&-e6^)=P9&`W-h+vF`numw}eKq!`V&cXFL9+p00$&MF#X$f2;(9~eXo#E8{ZQO$idz8<jdUCs0H`nq8j=PS{Qu9o`F-&#pTk4{dQ;%M9r`!$!w!772_InQ4*gsBVV8T%bFt6NkaQlYF3%B+`$+k*45#gp1kmuy?M61wpx}uVmmbMT4hPa#mksmSB`q;~xOQ!?x3zO+Z}Zw7tO*-?QtfoNw>IVW*7la{b@#4xu3c4f_lmLsL}Sn8hBB74-;V)9dW|?;2Hw65<(hHyIEO_rX}i9oo<PYB5I`pjnt@Epg2p^tP|&2sU!$OLq!`J8bbGLsks?Zb5y`2GWC}#?OVNXgbb-cvC^(g3C|xGh2T*dDj3gKDBw-K@pjraOwsi3xEG6*Jj}lYU0jNm5!vIS7swv)AKKv&hxg!_Wxey@!__^yhL`MSAh6=G80F+12f@~l<{h%-LDWl~e#zVqE{w8~D*>jGj^&*QSkN{^Rj@(XA7Dwjcg5oGG{u;#*(1Pz1Nk0AQuYZ9#lOl){q}!kV`tPu$_JM@_p%VBF3J5v)>92pH@*Vt2H2kiqJe*+tP6&k~EGHxuf^WxyxMtqccTYCOJ5a#K`c%O0!|x%yk7WS{lJdI5*Zx%XsYS#C3jonH2(E<<^ppBC$U6I*5VM8Yg(rrKEc!s&oQ>$424PwBnTHFCzO?vj6n(Q7u=I6iFFLa?MflVA-~H_~0R-EheTmfmw?F!`?~ua&_L(z#A>!F9;ZBt)_Xz*|kqQ12E)7M#_Ypv6_I*f?e){geW-rs4vzJ4HM!$x@j~Y}w`xdCaDc+mC@_iSO8p|=2p<4Y;0RQW<4dKnc1ds^$Mb8~#gTVyq2jT2hL&R8nLY!K_fqI(j%S0m`&R+Z`0&Nla8&PPYxX7Xqq|aH1!ksg)e(kJa{n}Yv6n+xAu@bw@t5<e~j07k#?i1w*KN)p^VS$HwA=E?ubU~wWN5HwjjlCcoHOpdSmy8@&MerEvUZeN?=n6l&N{@11bQS$<bE70*ZdAyZ8^1>Ra+;AQUM!3*v1MU+i9@Y#x6)eH0AFBB(#}FmdwNUK&I*>KC7AYp(n(<Z%e3S^O(sZ8k?`aQ_Oru)3<g8A7yy;Ukqliil06r+`{ai&+)BQ6BoJ1|jbzHU@Z<_VF<fhX;R^cEd1l&Ej<n`mdvrD1+QX~4HvM+X)UgKm0^3^_W7^Z(TXt5kw=BW5x0I3ojynW3x<8S)_k&d-Rb=50s;~G1bOhg6<GqwPF0KwkR9s;nH<aChjDXa7s*0C=q&EMO@{*L9eWW&iWVqS>#&yiI^UTk$XA(4<=LTN$d2Zx2qi0`lnQHdfUts&fVyu38`@+r&_Jt)_{XH~aF`4yAC*<FtfV~2(3$!f{v`C+ntx<<`uNU;{r2|T*PoF?{i{Jz5fvB^Ev+sQIX!ac{p-oZ6^`y;R1zqr4sG2f9J-uR{8s5)+HC5Bc=b8Us`^;!jP@D}d4T{sD1%mbcR#rPVAs1NFUPLJDo`I&lyMm^@ySPwz5O|Ljk-Yjeq55KTYe%%iNc>K0?^JBdH+Pvsud!+KDu3H)Y@y%IIc3ljM~N5=M}}AmhK6|Ps^%RYoC~bs?k>bEr`K?ISI}^mV3tp0IKgvk&y6Bbs8(bZ{BvHdNyiV+@mxZGFRVVf7>k@<pWIzRpIm}PZUs+WCH#TJA5dRbTTIULT5|jdov@Ic=XGQOO>8kHIlU&fyMiXR1e5&q-T#}t3TNNo4xV=Pc;f%twyVS{3yjl6-gqsbr7XZOn`fY<Y_6cCY%aktA4i4VH&LdD1E8Rkj7^QE*l2<#J^NhjHFt?rJ{h=OB+YTieG$<hm_$UQ6FEgNQE7u;;eVik!tehUn+@aJVV-W}9|I2b9OzVk+@+7Z*;D$sJEt_ht|||Iiu``Pg5R(I8u|TanP!q8<*6lkQZctAUlyNS5<|<)?giEpHy4vvr&bg<S5Op}kyrof3OVXYpM028We7eGmH6Qcm=xh)V8|#!N9a*UPGwj@&M<ER-vJolQmE=Dz64T^(LK<gGLT6@<@!x-y?MFyvrhMK^6QtQ#4jknPOZgnuAs#)BfmZYj<i%%f2e>E6|j|*LO%NGuYbWGO~Ox73jWZ8B7Q%J+%dT>lW#MA4PA2BhKEn_q(k=Qx_ac|K?OTrrwyUY^j|6^*zEJY-PwO{X2J^}Y`_y+aKW?R(Vt!Tv&-M$&u^m2ve5m!GpmJ_HJe&a<)+ifsJZj`n^aoHYO<hII<?tka|N@>GE(VYkTV3}S?6T-0uMl=*$a<dl&7<ovsdVQjPYZ$F9&!II(ylfeLedsoP7mlznr}&uf6YdX5V_VZ>jVoz!Oe%Tvh^Imj|;KK074)&=`6{Gjw!UE*U3$DgR0QwgY?PV(nK$8o%w<emTamh2-Mi8Cb{mR<MrkE#t%2@m&v;ga{@#Rx%m~fgfR{e<Zz_k_m_q;ZpE_`aTXo8|ipTe|00VE%wD`Q@k5Y#0WHw+-nUDln@n(w8h7&Vz;(=b^Q;Lr)DerM87w$p4&*BpLrJ85Y8h{(qv121Oc+ef?@OOg|;p2EyV4ow=M0hU|U+A+owQ>WMaTXJ+3dh!4Lof>0ubX8x3G<-W2y$GzjoXp;TXrj_h<~`d}MKPGHFX4e9&YV_!}rk{Pv!7Ks%0Z)~4u`=5O}E;j!!Vw+iv|4(n5*;~OjvpoO%6Vl}U1oU#upb@)3ZB6k3YTKlCr%(O#i|QmE$E)i#<~`*kxt9np0OnyLqc(oy^gO4(!GXWnJiUlzV=<mSy=7x>1<S@#Jnhr8Yt@mRyGIFzKhItYcgjK5KxMN(k7uv^%2Me5UG-eYe{b&t+1;J0V_O)_zV>F{fQk#4q&QU>G%l(H_+?Mi#g-R~X#5Mvi>+&?*Z3_M3(JeGYfGHZkf(!A<<|>5U<*v}2g>6IA3hXGlt>R~UW#!5xPta5LeMvXfqFpkBex&U^KiNCBwczZJz%GC5XOn`#;#%lxa~i7!@wu{@Pr(XmGmNHBFBw9cc@F<1bXO$b_&~D&+RGEopwE*)sF(0PPYqn$1;oozh2MvTs^CKk#Va+WZe2yp0}LMOc7_#pB-ZMlc$FSLG}EQa5!#)j+Gh%w?Ak{F!q7h?yCUM9uKDH#c;57Z6Tp?YQupA<Mjv)Ov(p3DrlQscj%%o!H=J_e%X<(=((6+OO8;D^<dh4bX`a=NlaBbvRhCv6i{sB(#s$IQzkw<86^XtXcwc<fA|6*PN$Nkg7hB&cj9kh+NaQT%tJFxCS2+kjGgpj3}^>k`jH%6asfaHJUa!VIln^U6f;AT!JZA01;<SXOMw&TgCxQU6LL<4!UEQW1%<+?tqB&4*CG^H5xwM&lyHIWeTP!w(fK~+twWualGY7nh;OJ2JRgoF#isvhI6<n#yc4iBMIV3)S@GcjHD=0zH<H5%X3E2yPE?S<;t#qD^gBtI&@Z7nN(3FZ<66<~3e;lGpf>_?fxiUd{eDNn3yg)2f-pdTggBs%{3U%qoFqQ%snJydU;KMW&I#!!_~{~C`gLxl%xjox5<c^$mju!2=9fg(aT82JYUvq1r($aXgUNzo>(mAl3&v{^TeJT?3Gj5^pM9SulAG{JJRkFeW;~=1d|3a|(ZTWfb@nwq>|sv2*-KKi$FpycPT)_KwPW^~-<!RlK>M%a**Ajx2`EM0AG!3M*{dGu?;&~w=<xjE?9~uM<zK=|4LHuedxVro<!7Hwp-t(qivo4x<rIs5$p}#cBY>exV@<?aXWJXodk?C?hkl1G2eWTXMR;*;h1hGIcoJvFPBzK3WoDZs*y7Vo@@$p)KBppW0h`VuB5nH&Y&zR3*mSm+5NYTi;5th31rK8t0Q)s4O&+oaaGD#!3Yn_-@G4Z=ssPBCdm%z4W6<e=eL+F+grgn<!;Y~6+8jW&_wW{#qJU%T1LzNtPM|1#P$kS4l`||jcq`1v_0!jBW2zf?L4Vpjw_av%aEeG2<)($VQ)XUBt{gKlBuL6Lb8)RW+lz^bQ(JMiSFqwNB_=?x_tAAgVb;GS#;6haAMbboz1%@vUi2mU5=ifogdKlJ8Y=)^)d1h{CI|E$7`mY>i-J4SizI^jS9fB}GB@Q216nlk@s7t7v#5?<+(jdVPyP^7*C26zCBoUx2626H28i(sQ$XxrIS0h})st{>tu+fW|EaAt+bdXWmSO(eT|7=8#~)VTK~Y9MxB*&pdOHED(3QIOKsMM7!DXdijg$`P7{Mnf1xpED;xd$I7$D`}7;17t!W~Yqa57Rl?HkeMQ@tVZhhqheRbs#;Ogjqq)tIB~k$Zl34L{SQku1qgRJMb7YIYFEPZi0M%DK9@7L)}=$*C<U+bdX5wwJP?V1UAS_I0X8&%W|eEq&ozx%*Y7%QjH8o_#fPjXF)bCoFNOW54KkW-p@Ix5L?2P=k{GQ}Gw#fBp>``HHd>mgR`dv~n#-W-lWhP(i2&Cm1AtQ@<L!=q8n7q#wU1Xv@0&^D9t(j;SMQlAkUTCv)bD%^u|mWBbP38N0Yvj77xC&gSW@7#56$#mdg+GM*`*;tru#==1O(Moo82HwXX&fp#0JPZKv(PQ@wFC!kqJV^EHrhUf-<<VG>7#Hd{-zKb^wq>$1A=t|KEVsfy6SA3mi06SzHhlu6FhdwdkiNMqP$b~74v>WW)k|9~qURG9gl9=H53a_t~p$j-z?E=T^W?8?=-lT&CuzG5u;WeyVJgL9s#v5Wnt|l<ZBNemM0l5a1W1UN7N}>vCgM2exI<HaAi&7zpwbwy;BplC-^hlhZJ?)V+{@IA{SYhw_Kmoq?c4~Waa&9jB*jz}^pV|&(!FWA_9!(uC`inThP=?|U?m&_uqm%sb1&l?7g#TCh<LAi)v>8W2lWrVPz)Ui_EQJt1elA`7874k{?zoqrV0tm>4__ocT1teFokVopY0|)UgCV6{i6iNG&^8PFVly(16TZw8YEP%hP`lMYD*zdKF+^`0*A%fXCk<tvy!a`HON6&3OS^?ogVWu>$_A6HiUe&BVR~rSg%Z$Sl%O|HkjF0|oP@@zWBj481j2^_!J(K)s0^@u{0~Z}%|Me=7rKn-WLQ}Uu}hJ;QnfEf2^aX`3p5aofW;L#`SkI=)g+XD3j6%75+{-{Ee~&iY-zQ4y>v@U$QvPC?Kt*Jpxkq~#4K_(&0<T;sjZzBjMuWnyr<AihRJ2fY^KnR1)B$@Vi$cD2im!(%435}UgD`SX!)*-Cw2UEN?B{rqiDePGWIX(qaoh78qp22d^sz}djT(SZFn`BsByw;%?DD_C9u`)*}%!!DhEFAbwzDO)HzmLDj=qfTZJ)3JToJ92QuH3`D>XPv2Ck~IU_JkhdSVf1MHE$$F?va=qg5dHEhJ#*r|QRpeHfK%|Q=_V^wzMJvXb$;#5nk%bTE7T3%icsnW9YnrW35l%JPa&*4I{$i+vCEhMM5bz3lA%R+KDB$q3+IAZu6N9XCRK<G~9rgzN#&%cSz>?=+Pgl=LLTFk@Qs~9bvL(CU61P*Q3pwW`4V(pgoHTi<!UAHfB^F|ql8f1ed_p<Ez+|-V10kW>hoxQ-ozv1lraQ2NhdVf}|fKW?#&BF#wz~*jWpOK5nhb?oQvzpBCum_Iu`1AbsO&?AIgtlMwYU3FgqG?-V_DtCF;n#0XXk@uJ={-p4=oYc68i5KFoY^aVYcY1C2ZD<I{mc}VCnoDuBX>#h81HNP+FY2NIquC~lFQ&{gW0$K?0ZTa#kry?@fqPnkayv^T_#V%leBRD?0m@QAHM)b<inO<94GQw&pBenbGQju<f5}hHUV2_a5A;E!pYRuvN6*!dSALKBG*i^iaQ`l9lZPc5;u#+@7!bxn9NHef#C?DR_t~`NN!&hcW?fIEZMMCtk@-7_q?nv^83UFU7uY+g=CQ%V=#^m4tCsV46w2@D=Kgd2;UKCT0ygXG6so`<uPuTiU%c_WsER!7>Ij?`Gv^B5982L@dTgD2i6dw>dVmaU{1wkpva^Tzot3#tZtOLKx>jGVTdtKnGb2km=P&R{1}#@zVG(juB7Gdyk3;`I*E~%$JGfiJGweU3Zyma4U-`2ji;u;3wlnqwUF39{W;av3g=YIh<)i$boEq*kJKaOyVHPNVuxrcPlhs#5&>$yj3aWDy%Z<WK>6BAj~6OOI<H$KFJay`_<$Fy4-=$&eQ<!>m%R$<cJ^-9#XxB+AYutTS`|c(2JHf3Z0A;N;+F0ZjYb{->GC_oJC;9u0Wt<-zV&fbSguc1wQ>K)|G+TrFu<b@bTyW)b$ozl6Chyy5?H{l0y#NEh(kOb@aPC*NDk0h6KJ~6AT{iB2~S>v;#6c90GhsJG}B|X%8{7Li9Qm5S;CVU3Tp?d0PfTsnaHyL=sCJn@fSnEoNVCqRIAUs&YWy%m3gCdOKZ$23HO4YQZ2T?oc@$*YlTy)tz|PP3@79tjgjuL_QO_Wjwib^(B35&e&J4CGCI4HL<iFUWdcm;UkZj}vYtC?1V1OM7a!!?V~aaA<zM2*e?h2yB~+wF!4TS`8yIqjRt2Ql1YQ6#;;uY$v0yCI0Q*1D;|Mm71=v-HL8rO{*jxcz6}z!p4W$9E$)Z0sSpe|jn*u_|b%08et9|NkPhtbwMmxSdzxT(#0TLw9zcSh7PN2@3?nvstcETe`zbfTj(DS3kMEvQ`kG57gKUzY>r$$~hD4Lrf@)qiF_Db~0I?BIAXZFe!mjZYW`vo!k2BY^}ZBv|mGt>s{OK5u30sXL_@z5oIf{y)Eo)ZBOA6DuQ?{tEGC$P{$^XKea#OJ5){>#;l{(sa~?r8RMNS0r~34Qe+x#Y2LpPQ8WIR_w`W&s@CvEgCXgIB5X)XGp`-NM1?8mb!BR&Q#*vOi{!fqOwg=Nmi-lwaLuR%3qK4Q*xr2H%sJJu?q?X5UU{U)pn<>-sSRWvXZ^xek~5+aJy0f(g>d6~<xIrw~vL{zrQ?+OFf-iy`I(oqgwV-jH*;c>O|{i`KWZWT^b{(9gh8v@HHASW0I-dGkDVK~HoRS(eY>R_L7-ZiU|2J#`jbj5(kr#&nyC>&tF831y`k^-&mL8daKMH=bg7*sv+d@f0XBKvM^h*g)v^2QfVd=0dCYW7kR0c-)t+AF<@5n1?QjRgG3R7>zJX>lBUpQcMPcPKJ92<RqpAK$#nWti`$p7qoD@F<xJscxVq7o(ua)$5_EV)rY<82%}o0J2EX%w-Na$q0@vBh+NlKXxZlMyXC%8H91m<8|R(Ht7d$d+R7Rl9~>X6#aIqir16q44!|~H61k5R_RXbJ0ZExnOgzf;+~x;gnjmS>`I(52Q(3)9Dx?KzIWpw5#IK7EFX+k6?n2`K^d~zjT(Z54_`j~x);@AaUVvF~F|c5QrgFMSS#bOTT4}31#BZ5k4!&Etiv*MgHV6TafB1qT3`R+ujL>|Hru2|Z;-2i$UxArb5{#3;94{OJ!Tx!-f)S<hg?%hpin9d1*gyknMlyS9E)Q}z+pabm4}kO03a>DrA#o^B1=vjv*~F|vC_==0>cW>G1hnWD!f4={P$)nFz)xM>GFF5R<84B@0u~;A(sO+S+sAe={V;U>$NxYBHnxGLY!XUhn8Xp8$fsD4fZ(xebZ$lbQbeb7GrulEBMJTspfnv?bPTEKQ<B$2YZvtVWHB**`ty?&?iyc4jO%y_e>h3Z<<fR$;!Aei!6o(76{<>{|Mb`YlioGm(eW4L%8xd0CwS^A0o(xqb@Cn9J@j1%;CBaVIFTag1Wtgq>!-=nMChdT@0qXxydfK*vVof$Y6z&PBAwn?xNNFM;siogon+)EXbXOd{+Ech6>K1N8Xp~9fECQbQR)X;tTAMPOx+Z}fDsP}5W(v@f5s6*@nB;FKW0E>8s@<5QVfJ10k%^6#)@5aP;zdh_e!)zQvA&6i-h+ZCNL7z%TgH0?z1Pc3wk25n9x4`iO339u`eUEtI{y{?VGYoDVZr@(X`44GyAhH9nZe^*Y)QpyAq2Z$o&1<nA&+xH8MNK#%sKgAPLn(x+@$lo}Jk@9rlIS>6!t28VjHkdw*~H_Gc()L+D&A8mTc-`_nrNH44!BtD7*c?O%nnZ+uL{1gPMR<ln-sXp~_7q|6VUZM$iIzHwaLSkCfEd6WR!G<AH}0Wrr9vF*2?bCd^2sx$l2cfHv+$3x0@6W)$=hXFfERrNCGRG*9efOcN#T-x6PseBzmd1IqBhH*A27fra$bGuZXg2OnC`7e~KbO!ZbJzMFZo3r369Vqh)W2_5$HnPA1edP?IU9PMU?Q&&nxoq+YsK;(RT_4FOnDY~D$YJ792CO&`m`E?;^yD3YsA4qX_JhD-FZuF1jW^q4Y0SfiGH@irzKbCVx*e>qV5dhw&<j5U&AN>N0D=|kk3)n_H{Ib=YC2!gv;>2YP?$ogN$3ZGAt-6%428t|+zNEFo=~5n^&Bfp&(ponVJ<Y)8>_eLcY_fJYs8@hHfWyPt2RzgLbMQ_ifm}LScq;&9-p3YNEW{-%2_zw<;d-Zfr6^R=+|-^>jDQ6SGE?CwWmIaxUxcs$uhF`hyRq9pkfG{8z{(^=sB_@!-UMIIxRf8;E#IJ4{*1JY2rt~fL)i<EOjtPys^3V<tR!_PNS(L#eN_sG9(*p97{Aj%kU{$qN4;`6=+Ka+I%X1{0}shVg{-J?Z{Kf*{I6moD8Y#vQLKADVb+SlBs^mWKU_NhQUOVxB8T#fw@}O9j5K*Gmiqm%yQd<510mvwwuP%WlYgl<1QMdyRMByVvx`<d>b2rLxB%N>5_?<P^3}Dy!*haogiyo+oj>TldzRtcZj=VjT@WCbyqME6<&ELM+q9CfBf7fyLVrnU(x@oplDiM&XkJzKxJ_<rZwj*=$KZWpOcW!^GdY9S;~Sd(W%c;uB;G?vdl_!can%COxD@ps_oQ&8l?9j4$<iA_a_o<y?;V7F0TvzMDY!f+H>Ad(9=E`Vk7|u2#}>b1EDW(^iqF$fg#1zlD-Wh4=?B-Ak?;@mWGiBSy_!M{5zS}GhFguMi}E&g_^!}BI^Prg@RV|qajkeI9lKtnmo3zX;*oyRX-r}I9lYPK!?ZRoURco&>BhXv!pK)*eehi-+ghW6vlUD{5&Lfo~8E!hbjw7?^7SDTv;K^WEtr_`@iT7LDy2EQEq+qVl?~SLyu}#n@4F=z=lMf*2Y*a@!AD3`wC0Pl~--(WJliY6_$}?(M)fpv})5$m!G9ciO@<2`wU|=)CTE14rJfd_jh0$E?&etfr^#L6%CQiay^Ztz7`_IGP29iC7yHfW}u6}A-n1y`yI&;`^I0sgt=SpxN*nN!VKuXQMMX0ctU7eaU03`xsmk@sg_SJUO%Psy0HSO^1^Y}v`TBoFN#>t^NO;-DZoN2%HA2A0_?4D3b1$T2#IbGhKeMB>nJ~Vd#?7JhIw?{%vqY)9u#sQC)MkLVhWOKN;c1)8;;1{37Z(0`*Gmmofvp`>6DzlDcbfi8a<sPio<EevH!bhqYXun#N!0z7Mc#qH32i0<@W-VglvI5vG7M!j7+pqX36aakv@sI{RCaWMOThx7j3%;ONQ**J{RsemEXT08X@t&1YM9AUzjj-_`!V2AThiOX<T$W{@y~;^7MB6y%p^EdrMtu!q>Nwm2!j^7Cc3xC0{_`lk+m(4uRG-+sm1sksVOm_Ot=ex9p=*Tjp?beR&C;uS3|cMC9i@lIZ3ADDkVVO^GlcO~JxQX3!q)3+TB43G2Ufq`tK`lF5+nsxW3l^0W3St95ma)HZ3{xJBy64I}X5=Qs?R0W)%^*lVgeNr0>R>X9oVyzMsE&#Z~_DnWk{bVI^(6<Q%Fx*V~PC|!+ONXRZkE*IS<y_i%zy-j*=1)KEV^8Wp7$ujQNcug&+8xv{#hlgad8|CeASuufL)qm3W1%zyD)cI!8nq*Ex;~DCISvneQ7q2C7p9bvO>{5yr<VCJqr~qx^otC4qTOo|!*ZA_?4qhVIgjjCZz%Xw8fA;AqTlsht=+531Y7fv!j*N)GFtv0F+jxHWQPOci7NJ8rmXRV(??O1HsdFlyf7KL7VtoawBdNYR+38S$CFqVXo?nUZF1r1CF-d=V`}N)m_UpaV1qI~Xls&$Ec=n>_QrdNQtj%on&_k=&*CNXcLN+b~$n|pX&<00#t)ZlhAz#9SA;2VWR?4x0#;r$+OkVI>;!joJ*zB`@XZH1@*_VzYRJ0HAqr^^yLd_JQYDsHMbGEf`*}9ooFLM&MER#8dpt=8p@q9G<4xNl=Uyf&A>XauvcVgWPJs*MdYL5OD5FwknS0_A@?W<BAN%j><Pbca*E$v-&>oUswwZ>YQ`0Wn#!gGDq98cHw*Z%(RE+<iVx#RkmmH$|br|}^0w_&)}@V^@Y=6!eYK3>hH>j7pr@3~KuV;FJldO`fQa7UOjBNFf56Q0`%B^s&(mBwiCARMZ&32^-n$z~@#as8vak?0Oo7gKy}ZEWqWZ*Hw`?Cl@=gE$^X`<E{dl71gpxhK1-*$poL^F;adYkPgOdF6(vDN5VXjzQZ4g|*+hBfUt~=hk<EZge>gr61v4#43!S%a^;by=cb@vxeXm%ga?BN!M?8JsH7bc$pTezVcPb6SfqjPZLl?-KSI&W+MjO)agv|(qjLeP$`FUkc6?I#wbxd$v(<u0>5YuE=81yCFllTgM=536+DcfeGpd4IrKqW2iiiPYSneeswp(SFo;1cy>^78PkzOe8Xp0wp6hYKdU88X``0u?a_IBa!ydIimSLpQ2Ln*Vffmy5{0E*iM=F*`yy>e)5ssMt5=7}ooEEw{+B^s|@R&1SdfC^c1KmekYW8TFea4Fi4*ediEdmC}<9s!d#!1}7Ec_}=3-~yjfT?+}pWt<J{j?bNK+nD@CnLx0#*OS%R#ef|2fCd3-XOf5!a}4AB5zymeuS(JBXjTijobGgh?c1F?Ms4l?+K1I6SQ;!<=_3_U#{P~dke}PuC?3xTf2>u^wIVE4{qOY|I6+B5AJ^W0hQo&vMr;o>$Z6vY<EFCfZT|bACcL){df~=<A08#8w=n)t>QHtkUFrdfPYL1A7HNP4jQR}#NchniEtYB`WZFEIPtr2!W2wC^~}ElD~`wTsc9$+LGx3P5iNl&HtBn<&M!k1C!wE~X(sSHtks3v%j$vr(ZlyU96red*5N;0{sSA*I_No(5+Bf9;D7%sox~bU%~R#K9)=0Z7kVacBu-z&y8k2j1UIR`T`JngOhAC`&eiOl>yHzVGoYdP>HE!%t(~lduO@}}R(0miDj+-8Hg~s*1<SCuuUbt_fRhcY?~9%nNG!6qv0?Qk41+MMjl+SjkOcIaq-wB^^vwL@KhGV3;DX}MaD~jq0~R2V?>kp<oQq?D?{+q>?U{EO=J;lFuaSYz{&CUrm=LhdYdhN;JB?hSJk;&2D|=Uu0c;Nsm4}fr@OWGZw~gl+2t0lAC9*RO0+Jk$M$?70C92uOg#S29qy^#>eUU>N$_7EG=L-TI!(PIVV!RlnM%5ak13Q&Eat;dl^6MH*T7##xo)+5>|EOF2#}?zZUmk%_y1)Vdg2irQM{B*qwP%RcbJ%{vW*XCV1uPe6MF3FG2-b6wJ_W?FqWHU3<)~8iYV-m7`f9k5BXq1#KqERC$wqN7ZgZk9J=6|xc|#<Ta+rejXFdZ2dF9D*gc~0p7j-Jp+OV;L?&&h(_bq`in<dW5_d!dl!!;~}LciT10b<0QhKh*gK&Db<4mkb38d}ytkbPNS#P2is6{2NMOQn*>w5bnMf0wnB@nE@iOI{t@Hbb4;xGtSZaGd+ZcR^Kb57jiPjinn#W*S2kfl7(uN;5JtF%)ZPJ^>!4^7&bZ0{Dh27qP7%(OU^@xVo4w?hg-O*@f!+;u-wTa}0w!fagbm5VfCM-}rsjDWGM?Xe2e<GSCtWdm0$}Xdt(C_e?Lb5P-ye1Qo0|sV?m;%_8c!xIctadc)Ra5H+k@Zw}NGE?|lym2wSW?n1Lo44Dga@~(1J7<KXB-Rn?EjNE7><L+P|Gv{HH+cRz;8zj(XVB-+sEln+PaD*RId`S2vqmBwu{Q5L=3LenLmO9aNfF&ITi+>XL)~^E8Ch1sM8b+ZZHggCE6KDi?q|h7bL^Ukd5CLh7ZK8=bD2v0EMOyV7krV_Q00fBx`@;GH1alu+f5zQ;zMl@SZaqgd?DC*I+TqmLnuqIDX0F3;ww;c?7Y%Xv(3o6`2v+u`32axRhGFDjmzAzD@a}+~ADK<sf^t0H=Vt`N66*lm2MrAqG1AsDHwu6vw#(f=!l5840hA1?IV)40J7l(mOHYWC^0Vu3zy0;=>$im6L=L&s=0#!yVByNg80!~D$VdFdf^xJpY6R|b3IgvglYLMgF%f7PtJEfG<5erq_JLLO2pKGjX~I3_mtNPgCp%R;tHM7@0y-_W_E?h>682+_Rv!NH45TZk#MA@w*JKpsMKDO1rUZq-cd%d98>FYEbex(+XPGF}gdZIz@ebE+6Zxh#q`dZm)ic@Ng^8dIwqEC4kU%h>AiwYyI-f4=Ycs<(1pmb{c}?uT`ZRGv#g<N8YMqq%C#cg$Dtt`(*V~xO)OVzZ+YV|^8zIoNkob}8shl#FA{P}FP9nZazUl^}4kcuT#e%v~EA#?(2~;~zp-5k*D$x}_u(}JiHj$1@nS=fHP2!}iO!a1hw+AV9X@?F730!|ukN`0^QC9CYhPVu6Pn)!I!-@j??iO%DQKQ7^l`)zY+qk^wm76M==|fXg5Xx|B7HyzaUbvydhilDvG)~EfY}sjrW&pGcq=uO>c%;!LmMwXh>~;XCddeCXTIHN%G&Z|$E`b0rpDx=5*sz8>b9BsWZ8gvo6inK_^i!Lg0m${6lMoaiKn5+ZYvtEHFNp><>v<40d(qVI)=U8xMmK<g<Rb7oRAWzqkVyO6AX`b@vP~#CY-<xxJA@y-$uT1vPVKFnF(>hQn7u$KF!tsJt{`Cof)vSCKf3?%gX{0yZa=tv?+$FIk~VB)L$vf12n}?R8bL#2#58IeTNaWA+HS*%3xmTnLgn5flYs8BdeT+E8+Qp$5+nP^>~#NE(LjX*qLU)Gq0xy9oi=(xMzs;Jpa+r`Mtcwj!0##*BfJOCOOjiz?E3-wQG%Qb;&rMnG)S~w0hPUt=OmE@lI@tdNfN<h6%Js_*)$5-2LYRgQW#?yMNLfp0ONr7pZUtA`!!KWp;-to%|sVZ9}_3|&UzfI!yobR;hl#~28oFydax}^C0zu)as>7l<(M{NzRl)nv`~R`1WLy9pLOap6{TBIwV2apR=ygQcaKf+A)_^rV}*I6(fUi4Ew}69X;R{6)tdGYYO@N@2BqbO5m$VTDeq<vjxuGnqhMeZPE&%6D8oJ!A5QSEz5E#y0>9B49ahd<C%?2QSPLC&O>2KGL0p>?w_4|kh^FRPE6PnpZGs(@)c<mmX#==m=4EiPdA2q~Q*-dZR|gwM*-Ncgwut4ZRFh`uV10`;^#U@)aUk34xt0xHw$M(u02#B`QcF*w**4Trt#6|1aSTPfs90!@s%O(Hdod_TRkPdBYz^z({)tWNorlJta;39i#4?N<*)SQr$H6!!ghPj%lX<PR>DBHtD2a;9$C|Bh2ieQ&w!{X_pJ}X>7cM-ywLHEc4T;6t+9FLw^KgG(0=vne4%Y%?%NzyTsGG@o1_c=wTJQ8n(tWT)_>4Z_lcG(LKQ&I+*P^PG+6;@7AlA(!;3l7ES(`JkxOrsL;d9*~80I#wiZJRVePJ!^!!}%nsbr@zAZ=?bJQ}n$Xfs(Et2My_L7oB2Xgt3*=1a|KlA0r8F1Lmogo&I+wBp$9<G(4Xto9V?T_jG3m%}6NIW#|lg`~g$HlEhN6_~*)Wq~o9h6s~fhrnEE$9PGL^7Ox-&IKKZfz*b_A%`9CCv+*bYLMK)7Y8YY9r41SvP~-Uk@QamvXXl=c;b#zLD&41-wFde<+c?_#km!($l<!%=`dT&qF;eXKd_kSh^AN%cq)_U!Ywjw4ru=6f{^XuZ0jMez#b^5W(LkeJ~z-@yS`Kt>9C?OUIsvMBy0qW1F;a6L;$OHohqLMGuPKSH7Elh%v!AdA@-5*v(0IKN6NYp%BahQU1_=@eH#RZfGVS8{5Hvs;(oKd-8@`-ULiSZY@7^X0K!ZU?@Zgq5LZ%_^<%VE!RB7U;$#d$#&XAlh-Mi!gGA5mJwa*}Y|#{yD+AxAtrP&|3>%&Sa}aVlwrx{K$g(ycuC@K*LotJl-XGFKR6FghRoaGW+7{?Ooh%l>z=WgalxCciYIDR*X0(d7PHacVnVr;5STM&O3o}Z_W17jrP^Ke{W2swWi&WbS`fiLKMnD^N{R;1uNg|B^Iw@(WsqiKIxqhJ=2PMEL_v~IBozN@OnAI(dh7Zztrvu)i7}EXBo%tFnrDJxymq!&#umwerCKk(%SNT(g5FjG4{A~0tiYn>12+1m-M+yt*k0r2HX}&9|J8e@<jkQ%*T+X9S+P#_P`HM*x#SZ(>7V2Nl4-`*g)Wu84`)!K^biH(%%1z`5gHX;rnODK|xLo7dz9IwWF(UDhD_=Dp&x`vAi^>oM>+A89V+3x+SaX$jN|s~kliO*oo<WzSVtHll24kgH8TD9s!5H^7>}f@YgtskcD3(SF?aJ7magEcnNLGzVjU^sP<<=1Pi>txP*>n3w!t1kBZU5tUz_$AE({aPh{>*2fP?VifYHz)j7B|PErYNZ&B%snFseaO?m#LJ|x@B69t$j`~@$oz?e>4$9P31p!VSU92>pSgtKfcla@XnokcR#pIA_s<V(^x>Vvdu`v(0`eDDE4lCeB<8r2klQjy#L;VkFMXm-M;zZ2Y2qi!$(v5=pM3vHP!EoJ68~P2WA8P7zf+x7(cQ5!%v#j&j|MhD2NkB?&r_Ebk7NR6W=%8s4X8$*F#UkTJ`b6{lrIg&zSmeethdX&;r@t9hjk5Bz_8lHXUq2GvkT-jGG^QEP61^9oZcU8KaGpc)o7iI8vNo@Y>v=8vn_wMcFXK({Z+q?~q5x=APwzk?&`xx4D-IoW(ke=M3aqDBgiCIDz8DUPBRCo5rf?rIW#~A>DBT2<ZdF0>#n0qtd}jalD~nJ={@hjuY$ax)lHdUkKnj0jw8@f=7q(pfj-Y_z|YmmF+FYHZ5a2Zl*=?yfRN%m6$(7*Ub+5*b)h#K|AY<Zcxvb$hV|>!83>i;U}YZJix>KDC+_A$~?>@0oNHxKOv7#nCi4Vek&GCA_de2dvDlRQ#^fJdVP><@n96yEZv?<BL%~DIYO%P{bmRD83WiR5A#OH%Cfmepgh8!S6l-A@hI_{Oet{>#wpi=5fhf5t=@s7m!<vK6uq9r!TZRWcY^SyOd{#sd%r<XAM&{vS~_mP*6O<N+`yBCn>1<-@lLu7@Dpwamivf2O!J%nF?2%j{cGsff>Mm+Tn<xug7;&2iq{PCShU@O`7B@dV9fj|FjXv9<Mlz($<tuo$YbMpps_-EU3SuK>S8rr%C;=?Aw@-<kGSjyL3{@Zym){yul39%rB@1CbjhWVebY(poJIyGGT<2>VbuEd=k&0pM*B+L0&N{kv(@&zZ1LFF@_{xXKymGmxtA@1NRS#5(PKjtxXl#m7kINizujscLr`o~10w060NNM&Kn|VBP=B?y!&Kb3CN944S)&bNpbs5E*E(LotyQ9*t~~U<y!@2mu;-R0+WFw{8c-F+u8IuMCf6LPQ4mfm*FikTj@xwX$E9!|6GwTh?DJN=v$~9$MuupUoX_ddG<~Kk<2|N<&-7=7b!6f{dw4{yH$fLr#>2~~jeA5ad;C_aL=7kjk|=JYsWQf$xTDe;*VBqsdCP{wS+F!4iK#^vl*oy&Cdxmw7gI`bTlUkgg!+NINbGk#JCa752+f@VgHvb6PN-VmCBi&DarMRkka2*1#+XYT*15n0h#>eBPPXD{Z}GORbK`vGVnNugC9Uiiw??M3dB(6JOz6PeY?De&p42OXkqw*&;wQ?iHU(TMxF8I?w2QRwu)Kqb<QwIEoi0v&(dKs~RWp4gFtBP{SJ-FBja10BM{<mhpW!K`k$2DM9CQHj#<AaaQMW=CvCMFa&YWol!rek{Sz_V!ygUWPofB_T{mu@CHf2XSR_6+p+6;=NN_k-}oG}s8xPE&FmQj630gchuHbHIU*tB5t*4x3Zq%TpMOn?(<>{>j6dC+N5+A0MJPA-AWc}LLJ_r%^`J*(cE{$4fxwW&o*h2nN+G2vh%Rd1@t(lflz-kWIvoJGQXh}6|Pro%NH)sc(mG7;^6aNW-YND+>0LZq|d!u!8#RZ8TOxbz+j5xNObRgpqVwHWeA1&!awler9Tec8p;R^6=A+}tw7gX;RdfL9xq@y8x0X3M~wU<R}V;(COJhmoS_9t?A0OIfVv1otLs0d!rO11y4GkR`>yQl37&(+2@#1f_r$c%Mt>OVq+5(7F4174HQ>JPrXxvu&{P#f7I>Za&-$U1D5<g%;784)|jCswTZW9`WNbHv-nC^Jeyn4O#dwPx$*qQl8UDZl%?()>ymXux&~-wWD1<=e<1#cDlNy%g}y#J!MJ8NAeXbus(?g>TJU*7hnWHXWGuz?m11PrNbv-cEYNXmzMi;#ppaL&`x2rRYcD)I=5~U1EnN3&wXqT%=~e2+eBV6>XxSzNYl%B1Wkug(c6N|L&Y;G*ywZu(EZ66K%ui_C}KY;4M#?ib!0_m#AEiinLJ6ix7j1hsh(WjtYCs{lVN;SkL;ZXKTIj`sD7}|hQ?g1inhC1(I>53SV&6*9XxHbpHSdSD?3ZtFlNhOoYM=DM=7qkVNSI&Uw^XX+P*VfSz~BN0i6*4GtYe^e_+LdMFp+411$_~Pdzj?qfDpJ4?L=)C=VTMa(dT&+wuH)vE61ercgZ^u$CUS>`<ts57Qbv>@Bj?r~W#i@1mo-quoE}xxa*RqQ_0w=VN3i|1cN2<2q5R;*=!&mpjU8J<CqUkhv1yIu+p|kdYA@)=3UZBkKg`dHpz32n-6@=dt4Ps#OZZh~sSMU7>~;&FwhB`RsWS@{>5HY{~K1n-<iq15`-^PajbL^=eT`j-b5A^SQ8z?KpaVG-td`L&ncnI=KTj2B7!MZ@pFMcQNjd+yZUvDNfk<wzaih0Q+pjiQ9@mF9L;6yCoPbH2oo&7M+ZF!i<|Y`Tb$52RR4Gql1m3W=uIii&K|pj+}p5tKeo{^0{wOcaHM~D^$?JvQ=8EpTtY7(}iy1X=0l~FN+9^-wR73+x{Nq2+f77E)vIsNpQ)XAB}<vre&<cb-g0+1aaKy+b}?nSP{l8bAUNl)2S{wlD-BJ-YE9FJTMh<y+XE^0wStHH#|A&IFfjJ-(qP!^UNFbm;fC}sepy-9CqUmK<{On94Vhcl)Ccej>c)D3U5=43tT3hoFszpb4sF1m2~EK5NDvEDd5XOTr)g0kwqjBRS@OtTPLlplD!=$p-qV`QUQiKO-IR5)Y@zmg6mrrg=bGISk4}k79nW&y#-&0;M!f;9VjgvwT#2n6;*GOTtmOrOQ2rV3SN<!SYo%0Y%$9Gs#;Y<U0S$G)3TtJx{S6ur~E<&+47t&xZv8s%%yOke9^xbHwUmd@lBDv#PgVhg%$ZE)MI!6!((Pi^rVY10H_+kZj_wJf^gWZK*B^fw?rj1<!j`eEL*9oe}#WHruSfRv46rW)K8jM?PhJDS>~1bTc9+gXz{p_q9Da+iF}*`_an_8)E?1#w_m-)nW=D!vP#w7dW$7oLzKi<D|>Rx(n-<gKwmBRP-|{%fMl>H&ko!Nrm7vI0MsjZV2+c1wOezE-K&%E%;oqZ;~WDy^N%dLH#77Fy`S?fXgS6^uXM_q98?3^^T9@mF!tx|#EN>LX6&qqqKK4}+<K$~yR-5@phI_Dy_yzQZcj;n6<~8Ex7koy8WDUfDMZw8g+^qxd)y8%9dUcdY7JOU!L#%AP`ebnYt+8unxS|qOATn%SVITR9GV!oaXuSEwimTf!P1oyvR<^!_c?QnF&C$OY-lqkdrDS_F}IhC$}AX)xoQRPaiAtfx=;!95(lb1C`W@<#I_zCHOV!jR!5fwSpMNdcbwEJ<U-D$$c;c2U|1wKUPs@BxuURQdkwu>X9$$a!$hvJtC<<3`Z3a==pf1}tF2lW6zh~W$>x@h&D;YbBzyy1+gYEw;~Ec}4s?xDNl>rP1q7m_BRh1Hriwt34@c6&kUrLXbWC@8!aA>^DCor~?KkR+wVC<K?(3;ONCV2EChR8=SiOE!P}gy(-9Oc^=Pep@N7piQ5J^U4;?N-gIslX`9>B026BQ7#(KgQ{S)7|aX>H3<EwwMMzLCreMf3%rogp59lU<1otSxJ&gF-@Y9Me)}%X3orl}H=lP2LIcO`&v0RdQ;%O@GKbi)XjpLJzf}5*Dn@`MY@A`PxX`Ii<A^yQU6vo`8RA(0IMsCXb7Dn=(<UDAL}tcz%KJ5B4{AH#Th2BypWbFKdi*7oE7((0iT=2qlxc<>4{UlAeK?=ai9p_`+Ar??e{M{f#~6d1}RG4D5i!FzAPPg9;5?wYxCe3M%}|E28}@i^4okEH1%qvyGw9!u*y7o3K~PC?&nLF<o$8Yo*EBKW3_)pE$^7ywVXh4{~FQf-g-D5Y^H$m{=@{2E|Pf29GgA{64qj>pXImHXS`36^Wb*ww5^^Vdv>K3(~YV1<`65fYbC^w%@mrf{4@j81Z{T<Y#7=Vx|nn^L^JH9o%W0z%h<I-3QQyE#x3)`rN!8_7mKOe?)IUUPax|CBf8cx1FHdZrAOqn5m>KbsZ4U>+3vD>&9OIHgC!sw^H~IKK|&V`?nuFI01_G063vk>6Cn4!D1?u6Uwcd6Q>i3GkL6&ll)1LwVxmE&&d<LrB}0!6RTR@#0|kYE?fG99FI-Zf&el%u+^Ywx1NSca?`3=Udj#QvW(u>jhz2?-R^SHLwjCh`IFXMo9yn~NZofDsVhsaCG8b`d^0ep>!}ZAgVw(m<uf#Jc1{4mF3eRmF~{)c*2bQlHjHvM>H>6g80BxR>2QjAy&`|(yoN!*{Eh&osY(vl+B_KRG!ldnXWKN{5nFSzBa%?cA+P@$M;ktH(x|YKhtDi0JWAD|MI^I+E+-GUyyUW+QM5_9mQEOld&^q=*dw%jFw3(0DO<=N7x*$?^v@UEg*5>UeMZI6+phgnZMvS<D?%lT*;=Y1?aT2yl+toPRfIV&1SJMd3ATz(Z4C7Co91aPXN{m)X14;9x=l6FOiCV4H5iYB!^25){pfd>%?FZEX|)scaHT7Tot!fb&UlyI)Wsd(5&=R`g_nV6FtaGS`mW7EICapPhx5kzHM!n9dbYFiJVn=3S_tE`g)H?P8ILKcA!bGvI~(f*^+d1}&s<FNZW1TrySJ0!o3FYM*7+rJKJJ`sv4}LcT8hXqzOO~3S>HQ!GJ?<w)IykYGX_Hp&7n+i8D$W7owj~Ho~<&T^g0b2IvJUHQA6cGA!~9sG2<<@WV!m|v%Q@~x^Jy*=@@iWJi&a0o79uNos($F5EDJiB;yivLJiqFB??b80c)k4ctr;x8<}dFJ<cVl9N$>z2rf5K;N^3D@ayJi2nA|*Ii??*L?h~n8^!Hln0K}16{nUBKtp`^fIigAtB+nq0a9GsYM|bEKk-2(iR|_T!Al0L5>WNIoz$#aeXVO;(=Y<P+&+e;YV0@L4aU>_dt)id2BU=w4S%gSO!h!}m<^qNYK>dnoNTo8D#72XEht)TY$tKIWs=f2{a{ivdFh+*2DU*_fYCH)^lXSi+-R$m_Nb~M9_6-<nQ7(I(Suq~Lq5k>f_mGgxC+pAav5w-_M9lirnj=7UqOMvI!>7P-<(IxCS6=_5h3M>j0qj`x2bB6e5X^FN%CXKhjZjeb&hU}H+5*LFp6z%Uq$D1c7?Q;8bzvx`kF}#_+**1fQ6h91?iH@@n;zcD9>#<aUf?dw3!A8hRhzEvJ3WL$(T?5tO&kR7xg6~UeI5#TTn8WO^6Iqbn0bpifDdBU=A>%Og&NEBu3jOr6Da7UB+IOT6M;&)iYQ>TFkT%#SVaJ0rChF=nTX_hVX-jw?6#%VT1XWPE@p)V5=5H%}lAl-4w2&mJ~%>gEiW1zCWXef07Z%J#==iUdG>3(@r2m=dP)3iDr)gVdxr;EP-rVkm1{dyYD=_egFMNMdK&9<Z+iL5(G1n3=Yexr?<xhz1J&@zcp*fA9B;TpNw&VY?Mc%UaisOsN8aPdD3l&x!_CwJvMjHS(1Ue$Z<X<P^+MdIcH8#bm)5CxL-54jWL-<HjVGyy?3wTfN9PFh&_i0w|GFNhx#KfaxVym$+#*`lvj@^I)*yztk{+3?Z*?QMZ{@lUe1Bj5(k!wjPcnyby$b=f}qNB`OMo9^u3@10_!a!4(dm9<Xm=c5G^IeGpjVpERa%%))?3g=mV)$+tJmrk>ZlU&dym5q5VpiAB|yo0Wnt+X2%SaY`IZ7ovS`$d0t*=@(#tcm!(6g`KfrS>YWx{hEkDfh(e*-AAf*0*bnbNyiIrY)GPXd>Twv`9vg+MQ+6@Sv6YTsaA(Uq55qKUk>H%t19baHFQs7TP35#wIa9f6S#qgmeXcB9IKOBuC!H%nrsz_ZmX_HYP)HPvUFvT1HfEy0v|bV3GeqIloSGJx7%v*S%mYR_S}23<2vf$I3}NZ$v+)SS7LGrCuqWZ5P=t@hEMcN+=EMoPp3-B|YhZs{%tktIzsM7x9g^YKG=XH{Fo)kBpX0fnSrW5#j6yH61qo$eiJ&rThaQEw*?7wFc@L&htVXv{5!==WB+$Mw!toN;Zqu!6?Q|96<C8;w?fL%)HY(ps"
        SOURCE_HASHES = {
            "run_baseline.py": "2983f901ef8f02838ac54f77ea50ffeb1f11962d0fc7b3e71963d4f044d2a81d",
            "pilot_dev.jsonl": "60c29ebc5a058d10e1c0aaf27cfdf648993392f73604c51a2cba7c0d10e739fd",
            "model_pins.json": "e3c6541995da588ba8b367a2a54d1bc15939dc407955c38838b95cd26589a39c",
        }
        MODELS = (
            ("qwen3_1_7b", "Qwen/Qwen3-1.7B", "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e"),
            ("hypa_llama3_1_8b", "hypaai/Hypa-Llama3.1-8b-SFT", "030c33bcd2f181750324395f419b6050f39a7cff"),
        )
        PACKAGES = (
            "transformers==4.57.3", "accelerate==1.12.0", "bitsandbytes==0.48.2",
            "safetensors==0.7.0", "huggingface-hub==0.36.0", "tokenizers==0.22.1",
        )
        KAGGLE_REF = "eweewee2/woyengi-nigeria-pilot-001-20261206-38f6e325e715"
        KAGGLE_ID = 150011758
        KAGGLE_DRIVER = "6ced946d76e30b547a3fb078ee3c421e9e577182cbbd45f3d5ca756a35a83bf8"
        MAX_SECONDS = 1800
        MODEL_SECONDS = 650
        MAX_FILE_BYTES = 16 * 1024 * 1024
        MAX_TOTAL_BYTES = 64 * 1024 * 1024
        ROOT_FILES = {
            "PROTOCOL.json", "ADMISSION.json", "ATTEMPT.json", "execution.json",
            "hardware.json", "dependency_install.json", "dependency_install.log",
            "target_package_versions.json", "host_error.json", "qwen3_1_7b_supervisor.log",
            "hypa_llama3_1_8b_supervisor.log", "sources/run_baseline.py",
            "sources/pilot_dev.jsonl", "sources/model_pins.json",
            "dependency_install.status.json", "qwen3_1_7b_supervisor.status.json",
            "hypa_llama3_1_8b_supervisor.status.json",
        }
        MODEL_FILES = {
            "environment.json", "model_info.json", "run_config.json", "selected_dataset.jsonl",
            "worker.log", "worker_status.json", "progress.json", "predictions.jsonl",
            "choice_predictions.jsonl", "report.json",
        }

        @staticmethod
        def sha(raw):
            return hashlib.sha256(raw).hexdigest()

        @staticmethod
        def utc():
            return datetime.now(timezone.utc).isoformat()

        @classmethod
        def contract(cls):
            return {"schema": "woyengi-nigeria-pilot-molab-v1", "provider": "molab",
                    "execution": "interactive_foreground", "training": False,
                    "models": [{"slug": s, "repo_id": m, "revision": r} for s, m, r in cls.MODELS],
                    "sources": cls.SOURCE_HASHES, "packages": list(cls.PACKAGES),
                    "quantization": "NF4", "compute_dtype": "float16", "used_device": "cuda:0",
                    "required_visible_gpu_count": 1, "max_combined_experiment_seconds": cls.MAX_SECONDS,
                    "max_model_worker_seconds": cls.MODEL_SECONDS, "dependency_install_seconds": 300,
                    "finalization_reserve_seconds": 60, "max_examples_per_model": 48,
                    "max_input_tokens_per_example": 1024, "max_new_tokens_per_example": 8,
                    "max_total_input_tokens_per_model": 49152, "max_total_new_tokens_per_model": 384,
                    "seed": 20261206, "private_data": False, "credentials_embedded": False,
                    "paid_compute_allowed": False, "single_attempt": True,
                    "kaggle_attempt": {"ref": cls.KAGGLE_REF, "kernel_id": cls.KAGGLE_ID,
                                       "version": 1, "driver_sha256": cls.KAGGLE_DRIVER},
                    "timing_comparison": "Observed MoLab hardware only; not a T4 timing result",
                    "allocation_scope": "Experiment wall limit; not a provider session-shutdown or billing guarantee"}

        @classmethod
        def sources(cls):
            raw = zlib.decompress(base64.b85decode(cls.PAYLOAD_B85))
            if len(raw) > 2_000_000:
                raise ValueError("Embedded input limit exceeded")
            values = json.loads(raw)
            if set(values) != set(cls.SOURCE_HASHES):
                raise ValueError("Unexpected embedded files")
            result = {name: value.encode("utf-8") for name, value in values.items()}
            if any(cls.sha(result[name]) != digest for name, digest in cls.SOURCE_HASHES.items()):
                raise ValueError("Frozen input SHA256 mismatch")
            return result

        @classmethod
        def validate_admission(cls, raw, expected_sha, current_time=None):
            if not isinstance(raw, bytes) or not 0 < len(raw) <= 16384:
                raise ValueError("Upload the compact operator admission receipt")
            if not re.fullmatch(r"[0-9a-f]{64}", expected_sha or "") or cls.sha(raw) != expected_sha:
                raise ValueError("Receipt does not match the separately provided SHA256")
            item = json.loads(raw)
            required = {
                "schema": "woyengi-nigeria-pilot-molab-admission-v1",
                "producer": "root_operator", "kaggle_ref": cls.KAGGLE_REF,
                "kernel_id": cls.KAGGLE_ID, "version": 1, "driver_sha256": cls.KAGGLE_DRIVER,
                "read_only_provider_observation": True, "identity_verified": True,
                "free_molab_gpu_verified": True, "paid_compute_allowed": False,
                "original_outputs_assessed": True, "original_results_usable": False,
                "max_combined_experiment_seconds": cls.MAX_SECONDS,
            }
            allowed_keys = set(required) | {"provider_status", "observed_at_utc", "provider_receipt_sha256",
                                            "fallback_reason", "failure_cause_understood"}
            if set(item) != allowed_keys:
                raise ValueError("Admission receipt fields do not match the public schema")
            if any(item.get(k) != v or type(item.get(k)) is not type(v) for k, v in required.items()):
                raise ValueError("Admission identity or execution contract is not verified")
            if item["provider_status"] not in {"COMPLETE", "ERROR", "CANCEL_ACKNOWLEDGED"}:
                raise ValueError("Original Kaggle version 1 must be observed terminal before inference")
            reasons = {"COMPLETE": {"original_incomplete", "original_unusable"},
                       "ERROR": {"original_failed", "original_incomplete", "original_unusable"},
                       "CANCEL_ACKNOWLEDGED": {"confirmed_cancellation"}}
            if item["fallback_reason"] not in reasons[item["provider_status"]]:
                raise ValueError("Fallback reason does not match the terminal original attempt")
            if type(item["failure_cause_understood"]) is not bool or (
                    item["provider_status"] != "CANCEL_ACKNOWLEDGED" and item["failure_cause_understood"] is not True):
                raise ValueError("An unexplained original failure does not admit another run")
            if not isinstance(item["provider_receipt_sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", item["provider_receipt_sha256"]):
                raise ValueError("A root provider-observation receipt hash is required")
            if not isinstance(item["observed_at_utc"], str):
                raise ValueError("Admission observation timestamp is missing")
            observed = datetime.fromisoformat(item["observed_at_utc"].replace("Z", "+00:00"))
            if observed.tzinfo is None or observed.utcoffset().total_seconds() != 0:
                raise ValueError("Admission observation must carry a UTC timezone")
            current_time = current_time or datetime.now(timezone.utc)
            age = (current_time - observed).total_seconds()
            if not -60 <= age <= 86400:
                raise ValueError("Admission observation is future-dated or older than 24 hours")
            return item

        @classmethod
        def qualify_gpu(cls):
            result = {"observed_at_utc": cls.utc(), "qualified": False, "provider": "molab",
                      "python": sys.version.split()[0], "machine": platform.machine(),
                      "used_device": "cuda:0", "quantization": "NF4", "compute_dtype": "float16",
                      "training": False, "inference_performed_by_qualification": False,
                      "t4_result": False, "provider_image_digest": None}
            try:
                import torch
                result.update(torch=str(torch.__version__), cuda_runtime=torch.version.cuda,
                              cuda_available=torch.cuda.is_available(), gpu_count=torch.cuda.device_count())
                result["gpus"] = []
                for i in range(result["gpu_count"]):
                    p = torch.cuda.get_device_properties(i)
                    result["gpus"].append({"index": i, "name": p.name, "total_memory_bytes": p.total_memory,
                                           "compute_capability": [p.major, p.minor]})
                result["torch_cuda_arches"] = torch.cuda.get_arch_list() if result["cuda_available"] else []
                result["qualified"] = (result["cuda_available"] and result["gpu_count"] == 1
                                       and result["gpus"][0]["total_memory_bytes"] >= 15 * 1024**3)
                result["qualification_scope"] = "CUDA discovery and memory only; NF4/model compatibility remains untested"
            except Exception as error:
                result["error_type"] = type(error).__name__
            return result

        @staticmethod
        def write_json(path, value, exclusive=False):
            path.parent.mkdir(parents=True, exist_ok=True)
            if exclusive:
                with path.open("x", encoding="utf-8") as stream:
                    json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
            else:
                temporary = path.with_name(path.name + ".tmp")
                with temporary.open("w", encoding="utf-8") as stream:
                    json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
                    stream.write("\n")
                    stream.flush()
                    os.fsync(stream.fileno())
                os.replace(temporary, path)

        @classmethod
        def allowed(cls, relative):
            if relative in cls.ROOT_FILES:
                return True
            parts = relative.split("/")
            if parts[0] not in {m[0] for m in cls.MODELS}:
                return False
            return ((len(parts) == 2 and parts[1] in cls.MODEL_FILES)
                    or (len(parts) == 3 and parts[1] == "examples"
                        and re.fullmatch(r"[0-9]{6}\.json", parts[2]) is not None
                        and int(parts[2][:6]) < 48))

        @classmethod
        def envelope(cls, root):
            snapshots, total = {}, 0
            for path in sorted(root.rglob("*")):
                name = str(path.relative_to(root))
                if not path.is_file() or path.is_symlink() or not cls.allowed(name):
                    continue
                if path.stat().st_size > cls.MAX_FILE_BYTES:
                    raise ValueError("Scoped evidence file exceeds size bound")
                raw = path.read_bytes()
                total += len(raw)
                if len(raw) > cls.MAX_FILE_BYTES or total > cls.MAX_TOTAL_BYTES:
                    raise ValueError("Scoped evidence exceeds byte bound")
                snapshots[name] = raw
            manifest = {"schema": "nigeria-molab-output-v1", "created_at_utc": cls.utc(),
                        "snapshot_scope": "Allowed files as read; may include incomplete model work",
                        "files": [{"path": k, "bytes": len(v), "sha256": cls.sha(v)} for k, v in snapshots.items()]}
            cls.write_json(root / "OUTPUT_MANIFEST.json", manifest)
            temporary = root / "evidence.zip.tmp"
            with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
                for name, raw in snapshots.items():
                    archive.writestr(name, raw)
                archive.writestr("OUTPUT_MANIFEST.json", json.dumps(manifest, indent=2) + "\n")
            os.replace(temporary, root / "evidence.zip")
            return root / "evidence.zip"

        @staticmethod
        def proc_identity(pid):
            try:
                values = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
                return {"state": values[0], "parent": int(values[1]), "start": values[19]}
            except (OSError, ValueError, IndexError):
                return None

        @classmethod
        def track_descendants(cls, root_pid, known):
            root_identity = cls.proc_identity(root_pid)
            if root_identity is None or (root_pid in known and known[root_pid] != root_identity["start"]):
                return
            table = {}
            for path in Path("/proc").iterdir():
                if path.name.isdigit():
                    pid = int(path.name)
                    value = cls.proc_identity(pid)
                    if value is not None:
                        table[pid] = value
            selected, changed = {root_pid}, True
            while changed:
                changed = False
                for pid, item in table.items():
                    if item["parent"] in selected and pid not in selected:
                        selected.add(pid)
                        changed = True
            for pid in selected:
                if pid in table:
                    known[pid] = table[pid]["start"]

        @classmethod
        def cleanup(cls, process, known):
            cls.track_descendants(process.pid, known)
            for signum in (signal.SIGTERM, signal.SIGKILL):
                for pid, start in sorted(known.items(), reverse=True):
                    actual = cls.proc_identity(pid)
                    if actual and actual["start"] == start and actual["state"] not in {"Z", "X"}:
                        try:
                            os.kill(pid, signum)
                        except ProcessLookupError:
                            pass
                try:
                    process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    pass
                time.sleep(0.1)
            return all((actual := cls.proc_identity(pid)) is None or actual["start"] != start
                       or actual["state"] in {"Z", "X"} for pid, start in known.items())

        @classmethod
        def foreground(cls, command, env, log_path, seconds, deadline, tick):
            started, last_tick, known = time.monotonic(), 0.0, {}
            timed_out, interrupted, process, clean = False, False, None, True
            try:
                with log_path.open("x", encoding="utf-8") as stream:
                    process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                               start_new_session=False)
                    cls.track_descendants(process.pid, known)
                    while process.poll() is None:
                        cls.track_descendants(process.pid, known)
                        if time.monotonic() - started >= seconds or time.monotonic() >= deadline - 60:
                            timed_out = True
                            break
                        if time.monotonic() - last_tick >= 10:
                            tick()
                            last_tick = time.monotonic()
                        time.sleep(0.5)
            except BaseException:
                interrupted = True
                raise
            finally:
                if process is not None:
                    clean = cls.cleanup(process, known)
                cls.write_json(log_path.with_suffix(".status.json"), {"exit_code": None if process is None else process.returncode,
                    "timed_out": timed_out, "interrupted": interrupted, "cleanup_complete": clean,
                    "elapsed_seconds": time.monotonic() - started})
            return {"exit_code": process.returncode, "timed_out": timed_out, "cleanup_complete": clean,
                    "elapsed_seconds": time.monotonic() - started}

        @classmethod
        def model_command(cls, source, output, model, revision):
            return [sys.executable, str(source / "run_baseline.py"), "--model", model, "--revision", revision,
                    "--dataset", str(source / "pilot_dev.jsonl"), "--dataset-sha256", cls.SOURCE_HASHES["pilot_dev.jsonl"],
                    "--output-dir", str(output), "--allow-download", "--device", "cuda:0", "--dtype", "float16",
                    "--quantization", "bnb4", "--max-examples", "48", "--max-input-tokens", "1024",
                    "--max-new-tokens", "8", "--max-total-input-tokens", "49152", "--max-total-new-tokens", "384",
                    "--max-wall-seconds", str(cls.MODEL_SECONDS), "--max-errors", "3", "--seed", "20261206"]

        @classmethod
        def summary(cls, root):
            rows = []
            for slug, model, revision in cls.MODELS:
                folder = root / slug
                row = {"model": model, "revision": revision[:12], "completed_examples": 0,
                       "status": "not started", "measurement": "MoLab GPU / NF4 / FP16"}
                try:
                    if (folder / "progress.json").is_file():
                        progress = json.loads((folder / "progress.json").read_text())
                        row.update(completed_examples=progress.get("completed_examples", 0), status="in progress")
                    if (folder / "worker_status.json").is_file():
                        row["status"] = json.loads((folder / "worker_status.json").read_text()).get("status")
                    if (folder / "report.json").is_file():
                        report = json.loads((folder / "report.json").read_text())
                        row["report_available"] = True
                        row["complete_selected_panel"] = report.get("complete_selected_panel", False)
                except (OSError, ValueError):
                    row["status"] = "checkpoint being written"
                rows.append(row)
            return rows

        @classmethod
        def results(cls, root):
            rows = []
            for slug, model, revision in cls.MODELS:
                path = root / slug / "report.json"
                if path.is_file():
                    report = json.loads(path.read_text())
                    for language, metrics in report.get("by_language", {}).items():
                        rows.append({"model": model, "language": language, **metrics})
            return rows

        @classmethod
        def output_root(cls):
            return Path.cwd() / cls.OUTPUT_NAME

        @classmethod
        def execute(cls, receipt_raw, expected_sha, root, tick):
            admission = cls.validate_admission(receipt_raw, expected_sha)
            source_bytes = cls.sources()
            hardware = cls.qualify_gpu()
            if not hardware["qualified"]:
                raise ValueError("Exactly one CUDA GPU with at least 15 GiB must qualify; no CPU fallback")
            root.mkdir(mode=0o700, exist_ok=False)
            started, deadline = time.monotonic(), time.monotonic() + cls.MAX_SECONDS
            state = {"schema": "nigeria-molab-execution-v1", "status": "RUNNING", "training": False,
                     "started_at_utc": cls.utc(), "models": [], "elapsed_seconds": 0.0}
            cls.write_json(root / "ATTEMPT.json", {"created_at_utc": cls.utc(), "single_attempt": True,
                           "admission_sha256": expected_sha, "sources": cls.SOURCE_HASHES}, exclusive=True)
            cls.write_json(root / "PROTOCOL.json", cls.contract(), exclusive=True)
            cls.write_json(root / "ADMISSION.json", admission, exclusive=True)
            cls.write_json(root / "hardware.json", hardware, exclusive=True)
            cls.write_json(root / "execution.json", state)
            source = root / "sources"
            source.mkdir()
            for name, raw in source_bytes.items():
                (source / name).write_bytes(raw)
            try:
                with tempfile.TemporaryDirectory(prefix="nigeria-molab-cache-") as temporary:
                    scratch = Path(temporary)
                    deps = scratch / "packages"
                    keep = {"PATH", "HOME", "LANG", "LC_ALL", "LD_LIBRARY_PATH", "CUDA_VISIBLE_DEVICES",
                            "NVIDIA_VISIBLE_DEVICES", "NVIDIA_DRIVER_CAPABILITIES", "CUDA_HOME",
                            "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE"}
                    env = {k: v for k, v in os.environ.items() if k in keep}
                    env.update(PYTHONPATH=str(deps), PYTHONUNBUFFERED="1", PYTHONNOUSERSITE="1",
                               HF_HOME=str(scratch / "hf"), HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
                               HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_PROGRESS_BARS="1",
                               HF_HUB_DOWNLOAD_TIMEOUT="30", HF_HUB_ETAG_TIMEOUT="30",
                               TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="4", MKL_NUM_THREADS="4",
                               PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK="1")
                    if importlib.util.find_spec("pip") is not None:
                        install = [sys.executable, "-m", "pip", "--isolated", "install", "--no-input",
                                   "--no-deps", "--only-binary=:all:", "--index-url", "https://pypi.org/simple",
                                   "--target", str(deps), *cls.PACKAGES]
                    elif shutil.which("uv"):
                        install = [shutil.which("uv"), "--no-config", "pip", "install", "--python", sys.executable,
                                   "--no-deps", "--only-binary", ":all:", "--index-url", "https://pypi.org/simple",
                                   "--target", str(deps), *cls.PACKAGES]
                    else:
                        raise RuntimeError("No supported wheel installer; image Torch will not be replaced")

                    def checkpoint(stage):
                        state["stage"] = stage
                        state["elapsed_seconds"] = time.monotonic() - started
                        cls.write_json(root / "execution.json", state)
                        archive = cls.envelope(root)
                        tick(stage, cls.summary(root), archive)

                    bootstrap = cls.foreground(install, env, root / "dependency_install.log", 300, deadline,
                                               lambda: checkpoint("Installing exact inference dependencies"))
                    cls.write_json(root / "dependency_install.json", bootstrap)
                    if bootstrap["exit_code"] != 0 or bootstrap["timed_out"] or not bootstrap["cleanup_complete"]:
                        raise RuntimeError("Pinned dependency bootstrap failed or timed out")
                    versions = {re.sub(r"[-_.]+", "-", d.metadata["Name"].lower()): d.version
                                for d in importlib.metadata.distributions(path=[str(deps)])}
                    cls.write_json(root / "target_package_versions.json", versions)
                    if any(versions.get(p.split("==")[0]) != p.split("==")[1] for p in cls.PACKAGES):
                        raise RuntimeError("Installed dependency versions differ from the pins")
                    for slug, model, revision in cls.MODELS:
                        cls.validate_admission(receipt_raw, expected_sha)
                        if deadline - time.monotonic() < cls.MODEL_SECONDS + 80:
                            state["models"].append({"model": model, "revision": revision, "started": False,
                                                    "reason": "insufficient_remaining_experiment_time"})
                            continue
                        command = cls.model_command(source, root / slug, model, revision)
                        result = cls.foreground(command, env, root / (slug + "_supervisor.log"), cls.MODEL_SECONDS,
                                                deadline, lambda: checkpoint("Running " + model))
                        result.update(model=model, revision=revision, started=True)
                        state["models"].append(result)
                        checkpoint("Finished " + model)
                        if not result["cleanup_complete"]:
                            raise RuntimeError("Owned process cleanup failed; next model is refused")
                    state["status"] = "COMPLETE" if len(state["models"]) == 2 and all(
                        m.get("started") and m.get("exit_code") == 0 and not m.get("timed_out")
                        and m.get("cleanup_complete") for m in state["models"]) else "INCOMPLETE"
            except BaseException as error:
                state["status"] = "FAILED_OR_INTERRUPTED"
                cls.write_json(root / "host_error.json", {"error_type": type(error).__name__,
                               "elapsed_seconds": time.monotonic() - started})
            finally:
                state["elapsed_seconds"] = time.monotonic() - started
                state["finished_at_utc"] = cls.utc()
                cls.write_json(root / "execution.json", state)
                archive = cls.envelope(root)
                tick(state["status"], cls.summary(root), archive)
            return state

    return (PilotRuntime,)


@app.cell(hide_code=True)
def _(PilotRuntime, mo):
    mo.vstack([
        mo.md("""
        # Nigeria Challenge: interactive baseline pilot

        Run the two fixed public language models on the same 48 development examples.
        This is an inference-only development check. It does not train a Woyengi model
        or establish a competitive benchmark win.

        **Before Run:** attach the free GPU through MoLab's notebook specifications
        control. Upload the root operator's admission receipt and enter its separately
        supplied SHA-256. That receipt must establish that Kaggle kernel **150011758,
        version 1** has reached a terminal state and that this MoLab GPU is free.
        Recover and assess the original outputs first. If they are usable, this
        fallback must not run. An unexplained failure also does not admit another run.

        Inference uses one CUDA GPU, sequential NF4/FP16 runs, at most 650 worker
        seconds per model, and a combined experiment budget of 1,800 seconds.
        Stay in this interactive notebook while it runs. Use marimo's interrupt
        control to stop the foreground cell; scoped checkpoints remain recoverable.

        This notebook is public. Upload only the compact admission JSON, with no
        credentials, personal data, signed URLs, or unrelated provider inventory.
        """),
        mo.ui.table([{"model": m, "revision": r} for _, m, r in PilotRuntime.MODELS],
                    selection=None, pagination=False, label="Frozen public models"),
        mo.md("Timing belongs to the observed MoLab hardware and NF4/FP16 execution. It is not a T4 timing result.")
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    gpu_refresh = mo.ui.run_button(label="Refresh GPU qualification")
    gpu_refresh
    return (gpu_refresh,)


@app.cell(hide_code=True)
def _(PilotRuntime, gpu_refresh, mo):
    gpu_refresh.value
    qualification = PilotRuntime.qualify_gpu()
    _gpu_rows = [{"GPU": item["name"], "VRAM GiB": round(item["total_memory_bytes"] / 1024**3, 2),
                  "CUDA capability": str(item["compute_capability"])} for item in qualification.get("gpus", [])]
    mo.vstack([
        mo.md("## GPU qualification"),
        mo.md("CUDA device discovery passed. Model and NF4 compatibility will be observed during the run."
              if qualification["qualified"] else "Attach exactly one CUDA GPU with at least 15 GiB, then refresh. Inference is blocked."),
        mo.ui.table(_gpu_rows, selection=None, pagination=False) if _gpu_rows else mo.md("No qualifying GPU observed."),
        mo.md("Torch: `" + qualification.get("torch", "unavailable") + "`; CUDA runtime: `"
              + str(qualification.get("cuda_runtime", "unavailable")) + "`. No model inference occurs in this cell.")
    ])
    return (qualification,)


@app.cell(hide_code=True)
def _(mo):
    receipt_file = mo.ui.file(filetypes=[".json"], multiple=False, kind="area", max_size=16384,
                              label="Root admission receipt (JSON)")
    receipt_sha = mo.ui.text(max_length=64, full_width=True, label="Separately supplied receipt SHA-256")
    mo.vstack([mo.md("## Admission"), receipt_file, receipt_sha,
               mo.md("The notebook validates an operator attestation; it has no Kaggle credentials and does not query or cancel Kaggle.")])
    return receipt_file, receipt_sha


@app.cell(hide_code=True)
def _(PilotRuntime, mo, receipt_file, receipt_sha):
    admission = {"ok": False, "message": "Waiting for a terminal-state receipt and matching SHA-256."}
    if receipt_file.value and receipt_sha.value:
        try:
            _checked_receipt = PilotRuntime.validate_admission(receipt_file.value[0].contents, receipt_sha.value.strip())
            admission = {"ok": True, "receipt": _checked_receipt,
                         "message": "Receipt validated: Kaggle status " + _checked_receipt["provider_status"] + "."}
        except Exception as _error:
            admission = {"ok": False, "message": "Admission refused: " + str(_error)}
    mo.md(admission["message"]).callout(kind="success" if admission["ok"] else "warn")
    return (admission,)


@app.cell(hide_code=True)
def _(admission, mo, qualification):
    run_pilot = mo.ui.run_button(label="Run both frozen baselines — one attempt, at most 30 minutes",
                                disabled=not (admission["ok"] and qualification["qualified"]),
                                kind="warn", full_width=True)
    run_pilot
    return (run_pilot,)


@app.cell(hide_code=True)
def _(PilotRuntime, admission, mo, qualification, receipt_file, receipt_sha, run_pilot):
    mo.stop(not run_pilot.value, mo.md("Inference starts only after you select Run."))
    mo.stop(not admission["ok"] or not qualification["qualified"], mo.md("Admission or GPU qualification is incomplete."))
    _root = PilotRuntime.output_root()
    mo.stop(_root.exists(), mo.md("An attempt already exists in this workspace. Recover its evidence below; rerunning is refused."))

    def _show_progress(stage, rows, archive):
        _results = PilotRuntime.results(_root)
        _items = [mo.md("## " + stage), mo.ui.table(rows, selection=None, pagination=False),
                  mo.download(data=archive.read_bytes(), filename="nigeria_molab_pilot_001_evidence.zip",
                              mimetype="application/zip", label="Download current scoped evidence")]
        if _results:
            _items.append(mo.ui.table(_results, selection=None, pagination=False,
                                      label="Development results from the frozen runner; inspect coverage"))
        mo.output.replace(mo.vstack(_items))

    pilot_result = PilotRuntime.execute(receipt_file.value[0].contents, receipt_sha.value.strip(), _root, _show_progress)
    return (pilot_result,)


@app.cell(hide_code=True)
def _(mo):
    refresh_evidence = mo.ui.run_button(label="Recover or refresh this workspace's evidence")
    mo.vstack([mo.md("## Recover evidence after completion or interruption"), refresh_evidence,
               mo.md("The ZIP contains only the fixed inputs, admission/protocol receipts, hardware and dependency provenance, and model outputs. Model caches and credentials are excluded. A missing or incomplete report remains incomplete.")])
    return (refresh_evidence,)


@app.cell(hide_code=True)
def _(PilotRuntime, mo, refresh_evidence):
    mo.stop(not refresh_evidence.value)
    _existing_root = PilotRuntime.output_root()
    mo.stop(not _existing_root.is_dir(), mo.md("No local attempt exists yet."))
    _existing_archive = PilotRuntime.envelope(_existing_root)
    _existing_rows = PilotRuntime.results(_existing_root)
    mo.vstack([
        mo.ui.table(PilotRuntime.summary(_existing_root), selection=None, pagination=False),
        mo.ui.table(_existing_rows, selection=None, pagination=False) if _existing_rows else mo.md("No completed model report is available."),
        mo.download(data=_existing_archive.read_bytes(), filename="nigeria_molab_pilot_001_evidence.zip",
                    mimetype="application/zip", label="Download scoped evidence ZIP")
    ])
    return


if __name__ == "__main__":
    app.run()
