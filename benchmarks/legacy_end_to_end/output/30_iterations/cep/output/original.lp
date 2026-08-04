\ENCODING=ISO-8859-1
\Problem name: cep

Minimize
 obj1: 2.5 xM1 + 3.75 xM2 + 5 xM3 + 3 xM4 + 2.6 yP1M1 + 3.4 yP1M2 + 3.4 yP1M3
       + 2.5 yP1M4 + 1.5 yP2M1 + 2.4 yP2M2 + 2 yP2M3 + 3.6 yP2M4 + 4 yP3M1
       + 3.8 yP3M2 + 3.5 yP3M3 + 3.2 yP3M4 + 400 sP1 + 400 sP2 + 400 sP3
Subject To
 HRSM1: - xM1 + zM1 <= 500
 HRSM2: - xM2 + zM2 <= 500
 HRSM3: - xM3 + zM3 <= 500
 HRSM4: - xM4 + zM4 <= 500
 MAI:   0.08 zM1 + 0.04 zM2 + 0.03 zM3 + 0.01 zM4 <= 100
 CAPM1: zM1 - yP1M1 - yP2M1 - yP3M1 >= 0
 CAPM2: zM2 - yP1M2 - yP2M2 - yP3M2 >= 0
 CAPM3: zM3 - yP1M3 - yP2M3 - yP3M3 >= 0
 CAPM4: zM4 - yP1M4 - yP2M4 - yP3M4 >= 0
 DEMP1: 0.6 yP1M1 + 0.6 yP1M2 + 0.9 yP1M3 + 0.8 yP1M4 + sP1 >= 1499.9976
 DEMP2: 0.1 yP2M1 + 0.9 yP2M2 + 0.6 yP2M3 + 0.8 yP2M4 + sP2 >= 1499.9976
 DEMP3: 0.05 yP3M1 + 0.2 yP3M2 + 0.5 yP3M3 + 0.8 yP3M4 + sP3 >= 1499.9976
Bounds
 0 <= zM1 <= 2000
 0 <= zM2 <= 2000
 0 <= zM3 <= 3000
 0 <= zM4 <= 3000
End
