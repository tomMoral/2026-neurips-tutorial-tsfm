<!-- .slide: class="nb-cue" -->

<div class="play">▶</div>

## Now, in practice

[Notebook 01-forecasting, §0–3](nb:0-the-models-a-zoo-of-architectures-behind-one-interface): the models, a first forecast, an honest score

@tiny{@muted{Results of the notebook run below ↓}}

--

<!-- .slide: class="nb-result" -->

# [§1](nb:1-the-data-bike-counters-in-paris) The data: bike counters in Paris

@img[height=440px, center]{img/nb/s01_0.svg}

--

<!-- .slide: class="nb-result" -->

# [§2](nb:2-a-first-forecast-with-t0) A first forecast with t0

@img[height=440px, center]{img/nb/s02_0.svg}

--

<!-- .slide: class="nb-result" -->

# [§2](nb:2-a-first-forecast-with-t0) A first forecast with t0

@img[height=440px, center]{img/nb/s02_1.svg}

--

<!-- .slide: class="nb-result" -->

# [§2](nb:2-a-first-forecast-with-t0) A first forecast with t0

@img[height=440px, center]{img/nb/s02_2.svg}

--

<!-- .slide: class="nb-result" -->

# [§2](nb:2-a-first-forecast-with-t0) A first forecast with t0

@img[height=440px, center]{img/nb/s02_3.svg}

--

<!-- .slide: class="nb-result" -->

# [§3](nb:3-evaluating-on-many-forecast-origins) Evaluating on many forecast origins

@cols[1fr 1fr]{
<div class="nb-table">

<style type="text/css">
#T_20a3e_row0_col0, #T_20a3e_row0_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_20a3e">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_20a3e_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_20a3e_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_20a3e_level0_col2" class="col_heading level0 col2" >coverage</th>
      <th id="T_20a3e_level0_col3" class="col_heading level0 col3" >time (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_20a3e_level0_row0" class="row_heading level0 row0" >Chronos-2</th>
      <td id="T_20a3e_row0_col0" class="data row0 col0" >0.866</td>
      <td id="T_20a3e_row0_col1" class="data row0 col1" >0.141</td>
      <td id="T_20a3e_row0_col2" class="data row0 col2" >0.691</td>
      <td id="T_20a3e_row0_col3" class="data row0 col3" >0.933</td>
    </tr>
    <tr>
      <th id="T_20a3e_level0_row1" class="row_heading level0 row1" >Chronos-3</th>
      <td id="T_20a3e_row1_col0" class="data row1 col0" >0.870</td>
      <td id="T_20a3e_row1_col1" class="data row1 col1" >0.141</td>
      <td id="T_20a3e_row1_col2" class="data row1 col2" >0.798</td>
      <td id="T_20a3e_row1_col3" class="data row1 col3" >1.618</td>
    </tr>
    <tr>
      <th id="T_20a3e_level0_row2" class="row_heading level0 row2" >Timestral</th>
      <td id="T_20a3e_row2_col0" class="data row2 col0" >0.866</td>
      <td id="T_20a3e_row2_col1" class="data row2 col1" >0.142</td>
      <td id="T_20a3e_row2_col2" class="data row2 col2" >0.773</td>
      <td id="T_20a3e_row2_col3" class="data row2 col3" >6.030</td>
    </tr>
    <tr>
      <th id="T_20a3e_level0_row3" class="row_heading level0 row3" >t0</th>
      <td id="T_20a3e_row3_col0" class="data row3 col0" >0.890</td>
      <td id="T_20a3e_row3_col1" class="data row3 col1" >0.148</td>
      <td id="T_20a3e_row3_col2" class="data row3 col2" >0.685</td>
      <td id="T_20a3e_row3_col3" class="data row3 col3" >0.509</td>
    </tr>
    <tr>
      <th id="T_20a3e_level0_row4" class="row_heading level0 row4" >TiRex-2</th>
      <td id="T_20a3e_row4_col0" class="data row4 col0" >0.970</td>
      <td id="T_20a3e_row4_col1" class="data row4 col1" >0.157</td>
      <td id="T_20a3e_row4_col2" class="data row4 col2" >0.793</td>
      <td id="T_20a3e_row4_col3" class="data row4 col3" >8.014</td>
    </tr>
    <tr>
      <th id="T_20a3e_level0_row5" class="row_heading level0 row5" >TimesFM 3</th>
      <td id="T_20a3e_row5_col0" class="data row5 col0" >1.039</td>
      <td id="T_20a3e_row5_col1" class="data row5 col1" >0.170</td>
      <td id="T_20a3e_row5_col2" class="data row5 col2" >0.707</td>
      <td id="T_20a3e_row5_col3" class="data row5 col3" >5.502</td>
    </tr>
    <tr>
      <th id="T_20a3e_level0_row6" class="row_heading level0 row6" >Chronos</th>
      <td id="T_20a3e_row6_col0" class="data row6 col0" >0.973</td>
      <td id="T_20a3e_row6_col1" class="data row6 col1" >0.174</td>
      <td id="T_20a3e_row6_col2" class="data row6 col2" >0.413</td>
      <td id="T_20a3e_row6_col3" class="data row6 col3" >22.625</td>
    </tr>
    <tr>
      <th id="T_20a3e_level0_row7" class="row_heading level0 row7" >TabICL</th>
      <td id="T_20a3e_row7_col0" class="data row7 col0" >1.072</td>
      <td id="T_20a3e_row7_col1" class="data row7 col1" >0.177</td>
      <td id="T_20a3e_row7_col2" class="data row7 col2" >0.731</td>
      <td id="T_20a3e_row7_col3" class="data row7 col3" >22.180</td>
    </tr>
    <tr>
      <th id="T_20a3e_level0_row8" class="row_heading level0 row8" >Seasonal naive</th>
      <td id="T_20a3e_row8_col0" class="data row8 col0" >1.095</td>
      <td id="T_20a3e_row8_col1" class="data row8 col1" >0.217</td>
      <td id="T_20a3e_row8_col2" class="data row8 col2" >0.010</td>
      <td id="T_20a3e_row8_col3" class="data row8 col3" >0.000</td>
    </tr>
  </tbody>
</table>


</div>
}{
@img[height=400px, center]{img/nb/s03_1.svg}
}

--

<!-- .slide: class="nb-result" -->

# [§3](nb:3-evaluating-on-many-forecast-origins) Evaluating on many forecast origins

@img[height=440px, center]{img/nb/s03_2.svg}

--

<!-- .slide: class="nb-result" -->

# [§3](nb:3-evaluating-on-many-forecast-origins) Evaluating on many forecast origins, over 10 streets

<div class="nb-table">

<style type="text/css">
#T_08485_row0_col0, #T_08485_row0_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_08485">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_08485_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_08485_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_08485_level0_col2" class="col_heading level0 col2" >coverage</th>
      <th id="T_08485_level0_col3" class="col_heading level0 col3" >time (s)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_08485_level0_row0" class="row_heading level0 row0" >Chronos-3</th>
      <td id="T_08485_row0_col0" class="data row0 col0" >0.906</td>
      <td id="T_08485_row0_col1" class="data row0 col1" >0.171</td>
      <td id="T_08485_row0_col2" class="data row0 col2" >0.811</td>
      <td id="T_08485_row0_col3" class="data row0 col3" >2.778</td>
    </tr>
    <tr>
      <th id="T_08485_level0_row1" class="row_heading level0 row1" >Timestral</th>
      <td id="T_08485_row1_col0" class="data row1 col0" >0.936</td>
      <td id="T_08485_row1_col1" class="data row1 col1" >0.177</td>
      <td id="T_08485_row1_col2" class="data row1 col2" >0.779</td>
      <td id="T_08485_row1_col3" class="data row1 col3" >3.252</td>
    </tr>
    <tr>
      <th id="T_08485_level0_row2" class="row_heading level0 row2" >t0</th>
      <td id="T_08485_row2_col0" class="data row2 col0" >0.926</td>
      <td id="T_08485_row2_col1" class="data row2 col1" >0.178</td>
      <td id="T_08485_row2_col2" class="data row2 col2" >0.717</td>
      <td id="T_08485_row2_col3" class="data row2 col3" >2.807</td>
    </tr>
    <tr>
      <th id="T_08485_level0_row3" class="row_heading level0 row3" >Chronos-2</th>
      <td id="T_08485_row3_col0" class="data row3 col0" >0.937</td>
      <td id="T_08485_row3_col1" class="data row3 col1" >0.178</td>
      <td id="T_08485_row3_col2" class="data row3 col2" >0.683</td>
      <td id="T_08485_row3_col3" class="data row3 col3" >1.946</td>
    </tr>
    <tr>
      <th id="T_08485_level0_row4" class="row_heading level0 row4" >TimesFM 3</th>
      <td id="T_08485_row4_col0" class="data row4 col0" >0.936</td>
      <td id="T_08485_row4_col1" class="data row4 col1" >0.181</td>
      <td id="T_08485_row4_col2" class="data row4 col2" >0.741</td>
      <td id="T_08485_row4_col3" class="data row4 col3" >9.144</td>
    </tr>
    <tr>
      <th id="T_08485_level0_row5" class="row_heading level0 row5" >TiRex-2</th>
      <td id="T_08485_row5_col0" class="data row5 col0" >0.979</td>
      <td id="T_08485_row5_col1" class="data row5 col1" >0.186</td>
      <td id="T_08485_row5_col2" class="data row5 col2" >0.801</td>
      <td id="T_08485_row5_col3" class="data row5 col3" >9.420</td>
    </tr>
    <tr>
      <th id="T_08485_level0_row6" class="row_heading level0 row6" >Chronos</th>
      <td id="T_08485_row6_col0" class="data row6 col0" >0.984</td>
      <td id="T_08485_row6_col1" class="data row6 col1" >0.204</td>
      <td id="T_08485_row6_col2" class="data row6 col2" >0.420</td>
      <td id="T_08485_row6_col3" class="data row6 col3" >111.522</td>
    </tr>
    <tr>
      <th id="T_08485_level0_row7" class="row_heading level0 row7" >TabICL</th>
      <td id="T_08485_row7_col0" class="data row7 col0" >1.074</td>
      <td id="T_08485_row7_col1" class="data row7 col1" >0.209</td>
      <td id="T_08485_row7_col2" class="data row7 col2" >0.770</td>
      <td id="T_08485_row7_col3" class="data row7 col3" >88.275</td>
    </tr>
    <tr>
      <th id="T_08485_level0_row8" class="row_heading level0 row8" >Seasonal naive</th>
      <td id="T_08485_row8_col0" class="data row8 col0" >1.115</td>
      <td id="T_08485_row8_col1" class="data row8 col1" >0.264</td>
      <td id="T_08485_row8_col2" class="data row8 col2" >0.038</td>
      <td id="T_08485_row8_col3" class="data row8 col3" >0.000</td>
    </tr>
  </tbody>
</table>


</div>

@tiny{@muted{Mean over the 10 busiest streets, notebook run with N_COUNTERS = 10.}}
