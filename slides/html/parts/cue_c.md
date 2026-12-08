<!-- .slide: class="nb-cue" -->

<div class="play">▶</div>

## Now, in practice

[Notebook 01-forecasting, §6–10](nb:6-multivariate-both-directions-of-a-street): covariates, other sites, long history

@tiny{@muted{Results of the notebook run below ↓}}

--

<!-- .slide: class="nb-result" -->

# [§6](nb:6-multivariate-both-directions-of-a-street) Multivariate: both directions of a street

@cols[1fr 1fr]{
@img[height=400px, center]{img/nb/s06_0.svg}
}{
<div class="nb-table">

<style type="text/css">
#T_c1c4d_row0_col0, #T_c1c4d_row4_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_c1c4d">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_c1c4d_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_c1c4d_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_c1c4d_level0_col2" class="col_heading level0 col2" >coverage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_c1c4d_level0_row0" class="row_heading level0 row0" rowspan="2">t0</th>
      <th id="T_c1c4d_level1_row0" class="row_heading level1 row0" >independent</th>
      <td id="T_c1c4d_row0_col0" class="data row0 col0" >0.877</td>
      <td id="T_c1c4d_row0_col1" class="data row0 col1" >0.150</td>
      <td id="T_c1c4d_row0_col2" class="data row0 col2" >0.692</td>
    </tr>
    <tr>
      <th id="T_c1c4d_level1_row1" class="row_heading level1 row1" >joint</th>
      <td id="T_c1c4d_row1_col0" class="data row1 col0" >0.909</td>
      <td id="T_c1c4d_row1_col1" class="data row1 col1" >0.154</td>
      <td id="T_c1c4d_row1_col2" class="data row1 col2" >0.693</td>
    </tr>
    <tr>
      <th id="T_c1c4d_level0_row2" class="row_heading level0 row2" rowspan="2">Chronos-2</th>
      <th id="T_c1c4d_level1_row2" class="row_heading level1 row2" >independent</th>
      <td id="T_c1c4d_row2_col0" class="data row2 col0" >0.944</td>
      <td id="T_c1c4d_row2_col1" class="data row2 col1" >0.159</td>
      <td id="T_c1c4d_row2_col2" class="data row2 col2" >0.672</td>
    </tr>
    <tr>
      <th id="T_c1c4d_level1_row3" class="row_heading level1 row3" >joint</th>
      <td id="T_c1c4d_row3_col0" class="data row3 col0" >0.952</td>
      <td id="T_c1c4d_row3_col1" class="data row3 col1" >0.161</td>
      <td id="T_c1c4d_row3_col2" class="data row3 col2" >0.679</td>
    </tr>
    <tr>
      <th id="T_c1c4d_level0_row4" class="row_heading level0 row4" rowspan="2">Chronos-3</th>
      <th id="T_c1c4d_level1_row4" class="row_heading level1 row4" >independent</th>
      <td id="T_c1c4d_row4_col0" class="data row4 col0" >0.900</td>
      <td id="T_c1c4d_row4_col1" class="data row4 col1" >0.148</td>
      <td id="T_c1c4d_row4_col2" class="data row4 col2" >0.799</td>
    </tr>
    <tr>
      <th id="T_c1c4d_level1_row5" class="row_heading level1 row5" >joint</th>
      <td id="T_c1c4d_row5_col0" class="data row5 col0" >0.924</td>
      <td id="T_c1c4d_row5_col1" class="data row5 col1" >0.151</td>
      <td id="T_c1c4d_row5_col2" class="data row5 col2" >0.761</td>
    </tr>
    <tr>
      <th id="T_c1c4d_level0_row6" class="row_heading level0 row6" rowspan="2">Timestral</th>
      <th id="T_c1c4d_level1_row6" class="row_heading level1 row6" >independent</th>
      <td id="T_c1c4d_row6_col0" class="data row6 col0" >0.925</td>
      <td id="T_c1c4d_row6_col1" class="data row6 col1" >0.152</td>
      <td id="T_c1c4d_row6_col2" class="data row6 col2" >0.779</td>
    </tr>
    <tr>
      <th id="T_c1c4d_level1_row7" class="row_heading level1 row7" >joint</th>
      <td id="T_c1c4d_row7_col0" class="data row7 col0" >0.951</td>
      <td id="T_c1c4d_row7_col1" class="data row7 col1" >0.156</td>
      <td id="T_c1c4d_row7_col2" class="data row7 col2" >0.775</td>
    </tr>
  </tbody>
</table>


</div>
}

--

<!-- .slide: class="nb-result" -->

# [§6](nb:6-multivariate-both-directions-of-a-street) Multivariate: both directions of a street, over 10 streets

<div class="nb-table">

<style type="text/css">
#T_01475_row4_col0, #T_01475_row4_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_01475">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_01475_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_01475_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_01475_level0_col2" class="col_heading level0 col2" >coverage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_01475_level0_row0" class="row_heading level0 row0" rowspan="2">t0</th>
      <th id="T_01475_level1_row0" class="row_heading level1 row0" >independent</th>
      <td id="T_01475_row0_col0" class="data row0 col0" >0.927</td>
      <td id="T_01475_row0_col1" class="data row0 col1" >0.180</td>
      <td id="T_01475_row0_col2" class="data row0 col2" >0.719</td>
    </tr>
    <tr>
      <th id="T_01475_level1_row1" class="row_heading level1 row1" >joint</th>
      <td id="T_01475_row1_col0" class="data row1 col0" >0.930</td>
      <td id="T_01475_row1_col1" class="data row1 col1" >0.181</td>
      <td id="T_01475_row1_col2" class="data row1 col2" >0.727</td>
    </tr>
    <tr>
      <th id="T_01475_level0_row2" class="row_heading level0 row2" rowspan="2">Chronos-2</th>
      <th id="T_01475_level1_row2" class="row_heading level1 row2" >independent</th>
      <td id="T_01475_row2_col0" class="data row2 col0" >0.947</td>
      <td id="T_01475_row2_col1" class="data row2 col1" >0.184</td>
      <td id="T_01475_row2_col2" class="data row2 col2" >0.682</td>
    </tr>
    <tr>
      <th id="T_01475_level1_row3" class="row_heading level1 row3" >joint</th>
      <td id="T_01475_row3_col0" class="data row3 col0" >0.944</td>
      <td id="T_01475_row3_col1" class="data row3 col1" >0.183</td>
      <td id="T_01475_row3_col2" class="data row3 col2" >0.688</td>
    </tr>
    <tr>
      <th id="T_01475_level0_row4" class="row_heading level0 row4" rowspan="2">Chronos-3</th>
      <th id="T_01475_level1_row4" class="row_heading level1 row4" >independent</th>
      <td id="T_01475_row4_col0" class="data row4 col0" >0.910</td>
      <td id="T_01475_row4_col1" class="data row4 col1" >0.174</td>
      <td id="T_01475_row4_col2" class="data row4 col2" >0.814</td>
    </tr>
    <tr>
      <th id="T_01475_level1_row5" class="row_heading level1 row5" >joint</th>
      <td id="T_01475_row5_col0" class="data row5 col0" >0.915</td>
      <td id="T_01475_row5_col1" class="data row5 col1" >0.174</td>
      <td id="T_01475_row5_col2" class="data row5 col2" >0.777</td>
    </tr>
    <tr>
      <th id="T_01475_level0_row6" class="row_heading level0 row6" rowspan="2">Timestral</th>
      <th id="T_01475_level1_row6" class="row_heading level1 row6" >independent</th>
      <td id="T_01475_row6_col0" class="data row6 col0" >0.943</td>
      <td id="T_01475_row6_col1" class="data row6 col1" >0.180</td>
      <td id="T_01475_row6_col2" class="data row6 col2" >0.781</td>
    </tr>
    <tr>
      <th id="T_01475_level1_row7" class="row_heading level1 row7" >joint</th>
      <td id="T_01475_row7_col0" class="data row7 col0" >0.940</td>
      <td id="T_01475_row7_col1" class="data row7 col1" >0.180</td>
      <td id="T_01475_row7_col2" class="data row7 col2" >0.779</td>
    </tr>
  </tbody>
</table>


</div>

@tiny{@muted{Mean over the 10 busiest streets, notebook run with N_COUNTERS = 10.}}

--

<!-- .slide: class="nb-result" -->

# [§7](nb:7-covariates-known-in-advance-the-calendar) Covariates known in advance: the calendar

@img[height=440px, center]{img/nb/s07_0.svg}

--

<!-- .slide: class="nb-result" -->

# [§7](nb:7-covariates-known-in-advance-the-calendar) Covariates known in advance: the calendar

<div class="nb-table long">

<style type="text/css">
#T_2736c_row2_col2, #T_2736c_row2_col4, #T_2736c_row5_col5, #T_2736c_row8_col3, #T_2736c_row10_col1, #T_2736c_row11_col0 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_2736c">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_2736c_level0_col0" class="col_heading level0 col0" colspan="3">1h, 2048 steps</th>
      <th id="T_2736c_level0_col3" class="col_heading level0 col3" colspan="3">4h, 2048 steps</th>
    </tr>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level1" >&nbsp;</th>
      <th id="T_2736c_level1_col0" class="col_heading level1 col0" >public holiday</th>
      <th id="T_2736c_level1_col1" class="col_heading level1 col1" >school holiday</th>
      <th id="T_2736c_level1_col2" class="col_heading level1 col2" >neither</th>
      <th id="T_2736c_level1_col3" class="col_heading level1 col3" >public holiday</th>
      <th id="T_2736c_level1_col4" class="col_heading level1 col4" >school holiday</th>
      <th id="T_2736c_level1_col5" class="col_heading level1 col5" >neither</th>
    </tr>
    <tr>
      <th class="index_name level0" >model</th>
      <th class="index_name level1" >covariates</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
      <th class="blank col2" >&nbsp;</th>
      <th class="blank col3" >&nbsp;</th>
      <th class="blank col4" >&nbsp;</th>
      <th class="blank col5" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_2736c_level0_row0" class="row_heading level0 row0" rowspan="3">Chronos-2</th>
      <th id="T_2736c_level1_row0" class="row_heading level1 row0" >none</th>
      <td id="T_2736c_row0_col0" class="data row0 col0" >1.02</td>
      <td id="T_2736c_row0_col1" class="data row0 col1" >0.92</td>
      <td id="T_2736c_row0_col2" class="data row0 col2" >0.86</td>
      <td id="T_2736c_row0_col3" class="data row0 col3" >1.01</td>
      <td id="T_2736c_row0_col4" class="data row0 col4" >0.79</td>
      <td id="T_2736c_row0_col5" class="data row0 col5" >0.83</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row1" class="row_heading level1 row1" >public holidays</th>
      <td id="T_2736c_row1_col0" class="data row1 col0" >0.97</td>
      <td id="T_2736c_row1_col1" class="data row1 col1" >0.96</td>
      <td id="T_2736c_row1_col2" class="data row1 col2" >0.80</td>
      <td id="T_2736c_row1_col3" class="data row1 col3" >0.98</td>
      <td id="T_2736c_row1_col4" class="data row1 col4" >0.79</td>
      <td id="T_2736c_row1_col5" class="data row1 col5" >0.87</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row2" class="row_heading level1 row2" >+ school holidays</th>
      <td id="T_2736c_row2_col0" class="data row2 col0" >0.95</td>
      <td id="T_2736c_row2_col1" class="data row2 col1" >0.95</td>
      <td id="T_2736c_row2_col2" class="data row2 col2" >0.79</td>
      <td id="T_2736c_row2_col3" class="data row2 col3" >0.98</td>
      <td id="T_2736c_row2_col4" class="data row2 col4" >0.78</td>
      <td id="T_2736c_row2_col5" class="data row2 col5" >0.82</td>
    </tr>
    <tr>
      <th id="T_2736c_level0_row3" class="row_heading level0 row3" rowspan="3">Chronos-3</th>
      <th id="T_2736c_level1_row3" class="row_heading level1 row3" >none</th>
      <td id="T_2736c_row3_col0" class="data row3 col0" >1.02</td>
      <td id="T_2736c_row3_col1" class="data row3 col1" >0.96</td>
      <td id="T_2736c_row3_col2" class="data row3 col2" >0.82</td>
      <td id="T_2736c_row3_col3" class="data row3 col3" >1.03</td>
      <td id="T_2736c_row3_col4" class="data row3 col4" >0.89</td>
      <td id="T_2736c_row3_col5" class="data row3 col5" >0.76</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row4" class="row_heading level1 row4" >public holidays</th>
      <td id="T_2736c_row4_col0" class="data row4 col0" >0.95</td>
      <td id="T_2736c_row4_col1" class="data row4 col1" >0.91</td>
      <td id="T_2736c_row4_col2" class="data row4 col2" >0.81</td>
      <td id="T_2736c_row4_col3" class="data row4 col3" >1.00</td>
      <td id="T_2736c_row4_col4" class="data row4 col4" >0.89</td>
      <td id="T_2736c_row4_col5" class="data row4 col5" >0.75</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row5" class="row_heading level1 row5" >+ school holidays</th>
      <td id="T_2736c_row5_col0" class="data row5 col0" >0.92</td>
      <td id="T_2736c_row5_col1" class="data row5 col1" >0.89</td>
      <td id="T_2736c_row5_col2" class="data row5 col2" >0.80</td>
      <td id="T_2736c_row5_col3" class="data row5 col3" >0.96</td>
      <td id="T_2736c_row5_col4" class="data row5 col4" >0.85</td>
      <td id="T_2736c_row5_col5" class="data row5 col5" >0.72</td>
    </tr>
    <tr>
      <th id="T_2736c_level0_row6" class="row_heading level0 row6" rowspan="3">TabICL</th>
      <th id="T_2736c_level1_row6" class="row_heading level1 row6" >none</th>
      <td id="T_2736c_row6_col0" class="data row6 col0" >1.14</td>
      <td id="T_2736c_row6_col1" class="data row6 col1" >0.93</td>
      <td id="T_2736c_row6_col2" class="data row6 col2" >1.11</td>
      <td id="T_2736c_row6_col3" class="data row6 col3" >1.00</td>
      <td id="T_2736c_row6_col4" class="data row6 col4" >1.02</td>
      <td id="T_2736c_row6_col5" class="data row6 col5" >0.85</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row7" class="row_heading level1 row7" >public holidays</th>
      <td id="T_2736c_row7_col0" class="data row7 col0" >1.04</td>
      <td id="T_2736c_row7_col1" class="data row7 col1" >0.90</td>
      <td id="T_2736c_row7_col2" class="data row7 col2" >1.02</td>
      <td id="T_2736c_row7_col3" class="data row7 col3" >0.97</td>
      <td id="T_2736c_row7_col4" class="data row7 col4" >0.93</td>
      <td id="T_2736c_row7_col5" class="data row7 col5" >0.82</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row8" class="row_heading level1 row8" >+ school holidays</th>
      <td id="T_2736c_row8_col0" class="data row8 col0" >1.02</td>
      <td id="T_2736c_row8_col1" class="data row8 col1" >0.92</td>
      <td id="T_2736c_row8_col2" class="data row8 col2" >0.99</td>
      <td id="T_2736c_row8_col3" class="data row8 col3" >0.82</td>
      <td id="T_2736c_row8_col4" class="data row8 col4" >0.83</td>
      <td id="T_2736c_row8_col5" class="data row8 col5" >0.78</td>
    </tr>
    <tr>
      <th id="T_2736c_level0_row9" class="row_heading level0 row9" rowspan="3">Timestral</th>
      <th id="T_2736c_level1_row9" class="row_heading level1 row9" >none</th>
      <td id="T_2736c_row9_col0" class="data row9 col0" >0.98</td>
      <td id="T_2736c_row9_col1" class="data row9 col1" >0.89</td>
      <td id="T_2736c_row9_col2" class="data row9 col2" >0.84</td>
      <td id="T_2736c_row9_col3" class="data row9 col3" >1.02</td>
      <td id="T_2736c_row9_col4" class="data row9 col4" >0.86</td>
      <td id="T_2736c_row9_col5" class="data row9 col5" >0.78</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row10" class="row_heading level1 row10" >public holidays</th>
      <td id="T_2736c_row10_col0" class="data row10 col0" >0.88</td>
      <td id="T_2736c_row10_col1" class="data row10 col1" >0.85</td>
      <td id="T_2736c_row10_col2" class="data row10 col2" >0.83</td>
      <td id="T_2736c_row10_col3" class="data row10 col3" >0.96</td>
      <td id="T_2736c_row10_col4" class="data row10 col4" >0.84</td>
      <td id="T_2736c_row10_col5" class="data row10 col5" >0.79</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row11" class="row_heading level1 row11" >+ school holidays</th>
      <td id="T_2736c_row11_col0" class="data row11 col0" >0.86</td>
      <td id="T_2736c_row11_col1" class="data row11 col1" >0.88</td>
      <td id="T_2736c_row11_col2" class="data row11 col2" >0.81</td>
      <td id="T_2736c_row11_col3" class="data row11 col3" >0.91</td>
      <td id="T_2736c_row11_col4" class="data row11 col4" >0.82</td>
      <td id="T_2736c_row11_col5" class="data row11 col5" >0.75</td>
    </tr>
    <tr>
      <th id="T_2736c_level0_row12" class="row_heading level0 row12" rowspan="3">t0</th>
      <th id="T_2736c_level1_row12" class="row_heading level1 row12" >none</th>
      <td id="T_2736c_row12_col0" class="data row12 col0" >1.06</td>
      <td id="T_2736c_row12_col1" class="data row12 col1" >0.93</td>
      <td id="T_2736c_row12_col2" class="data row12 col2" >0.83</td>
      <td id="T_2736c_row12_col3" class="data row12 col3" >1.02</td>
      <td id="T_2736c_row12_col4" class="data row12 col4" >0.84</td>
      <td id="T_2736c_row12_col5" class="data row12 col5" >0.81</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row13" class="row_heading level1 row13" >public holidays</th>
      <td id="T_2736c_row13_col0" class="data row13 col0" >1.02</td>
      <td id="T_2736c_row13_col1" class="data row13 col1" >0.98</td>
      <td id="T_2736c_row13_col2" class="data row13 col2" >0.83</td>
      <td id="T_2736c_row13_col3" class="data row13 col3" >0.97</td>
      <td id="T_2736c_row13_col4" class="data row13 col4" >0.80</td>
      <td id="T_2736c_row13_col5" class="data row13 col5" >0.84</td>
    </tr>
    <tr>
      <th id="T_2736c_level1_row14" class="row_heading level1 row14" >+ school holidays</th>
      <td id="T_2736c_row14_col0" class="data row14 col0" >1.00</td>
      <td id="T_2736c_row14_col1" class="data row14 col1" >0.99</td>
      <td id="T_2736c_row14_col2" class="data row14 col2" >0.81</td>
      <td id="T_2736c_row14_col3" class="data row14 col3" >0.88</td>
      <td id="T_2736c_row14_col4" class="data row14 col4" >0.79</td>
      <td id="T_2736c_row14_col5" class="data row14 col5" >0.77</td>
    </tr>
  </tbody>
</table>


</div>

--

<!-- .slide: class="nb-result" -->

# [§7](nb:7-covariates-known-in-advance-the-calendar) Covariates known in advance: the calendar

@img[height=440px, center]{img/nb/s07_2.svg}

--

<!-- .slide: class="nb-result" -->

# [§8](nb:8-covariates-known-only-in-the-past-the-weather) Covariates known only in the past: the weather

@cols[1fr 1fr]{
@img[height=400px, center]{img/nb/s08_0.svg}
}{
<div class="nb-table">

<style type="text/css">
#T_6d01d_row8_col0, #T_6d01d_row8_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_6d01d">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_6d01d_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_6d01d_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_6d01d_level0_col2" class="col_heading level0 col2" >coverage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_6d01d_level0_row0" class="row_heading level0 row0" rowspan="3">t0</th>
      <th id="T_6d01d_level1_row0" class="row_heading level1 row0" >calendar</th>
      <td id="T_6d01d_row0_col0" class="data row0 col0" >0.920</td>
      <td id="T_6d01d_row0_col1" class="data row0 col1" >0.149</td>
      <td id="T_6d01d_row0_col2" class="data row0 col2" >0.750</td>
    </tr>
    <tr>
      <th id="T_6d01d_level1_row1" class="row_heading level1 row1" >calendar + past weather</th>
      <td id="T_6d01d_row1_col0" class="data row1 col0" >0.859</td>
      <td id="T_6d01d_row1_col1" class="data row1 col1" >0.142</td>
      <td id="T_6d01d_row1_col2" class="data row1 col2" >0.774</td>
    </tr>
    <tr>
      <th id="T_6d01d_level1_row2" class="row_heading level1 row2" >calendar + observed future weather (leakage)</th>
      <td id="T_6d01d_row2_col0" class="data row2 col0" >0.789</td>
      <td id="T_6d01d_row2_col1" class="data row2 col1" >0.131</td>
      <td id="T_6d01d_row2_col2" class="data row2 col2" >0.752</td>
    </tr>
    <tr>
      <th id="T_6d01d_level0_row3" class="row_heading level0 row3" rowspan="3">Chronos-2</th>
      <th id="T_6d01d_level1_row3" class="row_heading level1 row3" >calendar</th>
      <td id="T_6d01d_row3_col0" class="data row3 col0" >0.875</td>
      <td id="T_6d01d_row3_col1" class="data row3 col1" >0.140</td>
      <td id="T_6d01d_row3_col2" class="data row3 col2" >0.759</td>
    </tr>
    <tr>
      <th id="T_6d01d_level1_row4" class="row_heading level1 row4" >calendar + past weather</th>
      <td id="T_6d01d_row4_col0" class="data row4 col0" >0.878</td>
      <td id="T_6d01d_row4_col1" class="data row4 col1" >0.140</td>
      <td id="T_6d01d_row4_col2" class="data row4 col2" >0.763</td>
    </tr>
    <tr>
      <th id="T_6d01d_level1_row5" class="row_heading level1 row5" >calendar + observed future weather (leakage)</th>
      <td id="T_6d01d_row5_col0" class="data row5 col0" >0.797</td>
      <td id="T_6d01d_row5_col1" class="data row5 col1" >0.130</td>
      <td id="T_6d01d_row5_col2" class="data row5 col2" >0.731</td>
    </tr>
    <tr>
      <th id="T_6d01d_level0_row6" class="row_heading level0 row6" rowspan="3">Chronos-3</th>
      <th id="T_6d01d_level1_row6" class="row_heading level1 row6" >calendar</th>
      <td id="T_6d01d_row6_col0" class="data row6 col0" >0.836</td>
      <td id="T_6d01d_row6_col1" class="data row6 col1" >0.136</td>
      <td id="T_6d01d_row6_col2" class="data row6 col2" >0.772</td>
    </tr>
    <tr>
      <th id="T_6d01d_level1_row7" class="row_heading level1 row7" >calendar + past weather</th>
      <td id="T_6d01d_row7_col0" class="data row7 col0" >0.808</td>
      <td id="T_6d01d_row7_col1" class="data row7 col1" >0.132</td>
      <td id="T_6d01d_row7_col2" class="data row7 col2" >0.782</td>
    </tr>
    <tr>
      <th id="T_6d01d_level1_row8" class="row_heading level1 row8" >calendar + observed future weather (leakage)</th>
      <td id="T_6d01d_row8_col0" class="data row8 col0" >0.714</td>
      <td id="T_6d01d_row8_col1" class="data row8 col1" >0.116</td>
      <td id="T_6d01d_row8_col2" class="data row8 col2" >0.763</td>
    </tr>
    <tr>
      <th id="T_6d01d_level0_row9" class="row_heading level0 row9" rowspan="3">Timestral</th>
      <th id="T_6d01d_level1_row9" class="row_heading level1 row9" >calendar</th>
      <td id="T_6d01d_row9_col0" class="data row9 col0" >0.854</td>
      <td id="T_6d01d_row9_col1" class="data row9 col1" >0.139</td>
      <td id="T_6d01d_row9_col2" class="data row9 col2" >0.781</td>
    </tr>
    <tr>
      <th id="T_6d01d_level1_row10" class="row_heading level1 row10" >calendar + past weather</th>
      <td id="T_6d01d_row10_col0" class="data row10 col0" >0.812</td>
      <td id="T_6d01d_row10_col1" class="data row10 col1" >0.135</td>
      <td id="T_6d01d_row10_col2" class="data row10 col2" >0.776</td>
    </tr>
    <tr>
      <th id="T_6d01d_level1_row11" class="row_heading level1 row11" >calendar + observed future weather (leakage)</th>
      <td id="T_6d01d_row11_col0" class="data row11 col0" >0.742</td>
      <td id="T_6d01d_row11_col1" class="data row11 col1" >0.123</td>
      <td id="T_6d01d_row11_col2" class="data row11 col2" >0.759</td>
    </tr>
  </tbody>
</table>


</div>
}

--

<!-- .slide: class="nb-result" -->

# [§8](nb:8-covariates-known-only-in-the-past-the-weather) Covariates known only in the past: the weather, over 10 streets

<div class="nb-table">

<style type="text/css">
#T_43546_row8_col0, #T_43546_row8_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_43546">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_43546_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_43546_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_43546_level0_col2" class="col_heading level0 col2" >coverage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_43546_level0_row0" class="row_heading level0 row0" rowspan="3">t0</th>
      <th id="T_43546_level1_row0" class="row_heading level1 row0" >calendar</th>
      <td id="T_43546_row0_col0" class="data row0 col0" >0.902</td>
      <td id="T_43546_row0_col1" class="data row0 col1" >0.172</td>
      <td id="T_43546_row0_col2" class="data row0 col2" >0.778</td>
    </tr>
    <tr>
      <th id="T_43546_level1_row1" class="row_heading level1 row1" >calendar + past weather</th>
      <td id="T_43546_row1_col0" class="data row1 col0" >0.883</td>
      <td id="T_43546_row1_col1" class="data row1 col1" >0.168</td>
      <td id="T_43546_row1_col2" class="data row1 col2" >0.795</td>
    </tr>
    <tr>
      <th id="T_43546_level1_row2" class="row_heading level1 row2" >calendar + observed future weather (leakage)</th>
      <td id="T_43546_row2_col0" class="data row2 col0" >0.831</td>
      <td id="T_43546_row2_col1" class="data row2 col1" >0.159</td>
      <td id="T_43546_row2_col2" class="data row2 col2" >0.767</td>
    </tr>
    <tr>
      <th id="T_43546_level0_row3" class="row_heading level0 row3" rowspan="3">Chronos-2</th>
      <th id="T_43546_level1_row3" class="row_heading level1 row3" >calendar</th>
      <td id="T_43546_row3_col0" class="data row3 col0" >0.898</td>
      <td id="T_43546_row3_col1" class="data row3 col1" >0.169</td>
      <td id="T_43546_row3_col2" class="data row3 col2" >0.757</td>
    </tr>
    <tr>
      <th id="T_43546_level1_row4" class="row_heading level1 row4" >calendar + past weather</th>
      <td id="T_43546_row4_col0" class="data row4 col0" >0.898</td>
      <td id="T_43546_row4_col1" class="data row4 col1" >0.169</td>
      <td id="T_43546_row4_col2" class="data row4 col2" >0.750</td>
    </tr>
    <tr>
      <th id="T_43546_level1_row5" class="row_heading level1 row5" >calendar + observed future weather (leakage)</th>
      <td id="T_43546_row5_col0" class="data row5 col0" >0.847</td>
      <td id="T_43546_row5_col1" class="data row5 col1" >0.160</td>
      <td id="T_43546_row5_col2" class="data row5 col2" >0.735</td>
    </tr>
    <tr>
      <th id="T_43546_level0_row6" class="row_heading level0 row6" rowspan="3">Chronos-3</th>
      <th id="T_43546_level1_row6" class="row_heading level1 row6" >calendar</th>
      <td id="T_43546_row6_col0" class="data row6 col0" >0.877</td>
      <td id="T_43546_row6_col1" class="data row6 col1" >0.165</td>
      <td id="T_43546_row6_col2" class="data row6 col2" >0.792</td>
    </tr>
    <tr>
      <th id="T_43546_level1_row7" class="row_heading level1 row7" >calendar + past weather</th>
      <td id="T_43546_row7_col0" class="data row7 col0" >0.868</td>
      <td id="T_43546_row7_col1" class="data row7 col1" >0.163</td>
      <td id="T_43546_row7_col2" class="data row7 col2" >0.791</td>
    </tr>
    <tr>
      <th id="T_43546_level1_row8" class="row_heading level1 row8" >calendar + observed future weather (leakage)</th>
      <td id="T_43546_row8_col0" class="data row8 col0" >0.774</td>
      <td id="T_43546_row8_col1" class="data row8 col1" >0.145</td>
      <td id="T_43546_row8_col2" class="data row8 col2" >0.786</td>
    </tr>
    <tr>
      <th id="T_43546_level0_row9" class="row_heading level0 row9" rowspan="3">Timestral</th>
      <th id="T_43546_level1_row9" class="row_heading level1 row9" >calendar</th>
      <td id="T_43546_row9_col0" class="data row9 col0" >0.890</td>
      <td id="T_43546_row9_col1" class="data row9 col1" >0.169</td>
      <td id="T_43546_row9_col2" class="data row9 col2" >0.788</td>
    </tr>
    <tr>
      <th id="T_43546_level1_row10" class="row_heading level1 row10" >calendar + past weather</th>
      <td id="T_43546_row10_col0" class="data row10 col0" >0.869</td>
      <td id="T_43546_row10_col1" class="data row10 col1" >0.165</td>
      <td id="T_43546_row10_col2" class="data row10 col2" >0.778</td>
    </tr>
    <tr>
      <th id="T_43546_level1_row11" class="row_heading level1 row11" >calendar + observed future weather (leakage)</th>
      <td id="T_43546_row11_col0" class="data row11 col0" >0.818</td>
      <td id="T_43546_row11_col1" class="data row11 col1" >0.155</td>
      <td id="T_43546_row11_col2" class="data row11 col2" >0.761</td>
    </tr>
  </tbody>
</table>


</div>

@tiny{@muted{Mean over the 10 busiest streets, notebook run with N_COUNTERS = 10.}}

--

<!-- .slide: class="nb-result" -->

# [§9](nb:9-many-sites-every-counter-of-paris) Many sites: every counter of Paris

@cols[1fr 1fr]{
<div class="nb-table">

<style type="text/css">
#T_d5df0_row5_col0, #T_d5df0_row5_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_d5df0">
  <thead>
    <tr>
      <th class="index_name level0" >context length</th>
      <th id="T_d5df0_level0_col0" class="col_heading level0 col0" >168</th>
      <th id="T_d5df0_level0_col1" class="col_heading level0 col1" >2048</th>
    </tr>
    <tr>
      <th class="index_name level0" >model</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_d5df0_level0_row0" class="row_heading level0 row0" >Chronos-2</th>
      <td id="T_d5df0_row0_col0" class="data row0 col0" >1.079</td>
      <td id="T_d5df0_row0_col1" class="data row0 col1" >0.962</td>
    </tr>
    <tr>
      <th id="T_d5df0_level0_row1" class="row_heading level0 row1" >Chronos-2, cross-learning</th>
      <td id="T_d5df0_row1_col0" class="data row1 col0" >1.072</td>
      <td id="T_d5df0_row1_col1" class="data row1 col1" >0.941</td>
    </tr>
    <tr>
      <th id="T_d5df0_level0_row2" class="row_heading level0 row2" >Chronos-3</th>
      <td id="T_d5df0_row2_col0" class="data row2 col0" >1.054</td>
      <td id="T_d5df0_row2_col1" class="data row2 col1" >0.978</td>
    </tr>
    <tr>
      <th id="T_d5df0_level0_row3" class="row_heading level0 row3" >Chronos-3, cross-learning</th>
      <td id="T_d5df0_row3_col0" class="data row3 col0" >1.056</td>
      <td id="T_d5df0_row3_col1" class="data row3 col1" >0.970</td>
    </tr>
    <tr>
      <th id="T_d5df0_level0_row4" class="row_heading level0 row4" >Seasonal naive</th>
      <td id="T_d5df0_row4_col0" class="data row4 col0" >1.155</td>
      <td id="T_d5df0_row4_col1" class="data row4 col1" >1.155</td>
    </tr>
    <tr>
      <th id="T_d5df0_level0_row5" class="row_heading level0 row5" >t0</th>
      <td id="T_d5df0_row5_col0" class="data row5 col0" >1.004</td>
      <td id="T_d5df0_row5_col1" class="data row5 col1" >0.919</td>
    </tr>
  </tbody>
</table>


</div>
}{
@img[height=400px, center]{img/nb/s09_1.svg}
}

--

<!-- .slide: class="nb-result" -->

# [§10](nb:10-a-year-and-more-of-history) A year and more of history

<div class="nb-table long">

<style type="text/css">
#T_8a1c2_row5_col0, #T_8a1c2_row5_col1, #T_8a1c2_row6_col2 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_8a1c2">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_8a1c2_level0_col0" class="col_heading level0 col0" >2048</th>
      <th id="T_8a1c2_level0_col1" class="col_heading level0 col1" >8192</th>
      <th id="T_8a1c2_level0_col2" class="col_heading level0 col2" >16384</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_8a1c2_level0_row0" class="row_heading level0 row0" rowspan="4">Chronos-2</th>
      <th id="T_8a1c2_level1_row0" class="row_heading level1 row0" >all weeks</th>
      <td id="T_8a1c2_row0_col0" class="data row0 col0" >0.87</td>
      <td id="T_8a1c2_row0_col1" class="data row0 col1" >0.88</td>
      <td id="T_8a1c2_row0_col2" class="data row0 col2" >0.88</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row1" class="row_heading level1 row1" >neither</th>
      <td id="T_8a1c2_row1_col0" class="data row1 col0" >0.86</td>
      <td id="T_8a1c2_row1_col1" class="data row1 col1" >0.86</td>
      <td id="T_8a1c2_row1_col2" class="data row1 col2" >0.86</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row2" class="row_heading level1 row2" >public holiday</th>
      <td id="T_8a1c2_row2_col0" class="data row2 col0" >1.02</td>
      <td id="T_8a1c2_row2_col1" class="data row2 col1" >1.03</td>
      <td id="T_8a1c2_row2_col2" class="data row2 col2" >1.03</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row3" class="row_heading level1 row3" >school holiday</th>
      <td id="T_8a1c2_row3_col0" class="data row3 col0" >0.92</td>
      <td id="T_8a1c2_row3_col1" class="data row3 col1" >0.92</td>
      <td id="T_8a1c2_row3_col2" class="data row3 col2" >0.92</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level0_row4" class="row_heading level0 row4" rowspan="4">Chronos-3</th>
      <th id="T_8a1c2_level1_row4" class="row_heading level1 row4" >all weeks</th>
      <td id="T_8a1c2_row4_col0" class="data row4 col0" >0.86</td>
      <td id="T_8a1c2_row4_col1" class="data row4 col1" >0.83</td>
      <td id="T_8a1c2_row4_col2" class="data row4 col2" >0.70</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row5" class="row_heading level1 row5" >neither</th>
      <td id="T_8a1c2_row5_col0" class="data row5 col0" >0.82</td>
      <td id="T_8a1c2_row5_col1" class="data row5 col1" >0.76</td>
      <td id="T_8a1c2_row5_col2" class="data row5 col2" >0.70</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row6" class="row_heading level1 row6" >public holiday</th>
      <td id="T_8a1c2_row6_col0" class="data row6 col0" >1.02</td>
      <td id="T_8a1c2_row6_col1" class="data row6 col1" >0.99</td>
      <td id="T_8a1c2_row6_col2" class="data row6 col2" >0.70</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row7" class="row_heading level1 row7" >school holiday</th>
      <td id="T_8a1c2_row7_col0" class="data row7 col0" >0.96</td>
      <td id="T_8a1c2_row7_col1" class="data row7 col1" >0.96</td>
      <td id="T_8a1c2_row7_col2" class="data row7 col2" >0.72</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level0_row8" class="row_heading level0 row8" rowspan="4">TabICL + calendar</th>
      <th id="T_8a1c2_level1_row8" class="row_heading level1 row8" >all weeks</th>
      <td id="T_8a1c2_row8_col0" class="data row8 col0" >0.96</td>
      <td id="T_8a1c2_row8_col1" class="data row8 col1" >0.88</td>
      <td id="T_8a1c2_row8_col2" class="data row8 col2" >0.81</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row9" class="row_heading level1 row9" >neither</th>
      <td id="T_8a1c2_row9_col0" class="data row9 col0" >0.99</td>
      <td id="T_8a1c2_row9_col1" class="data row9 col1" >0.92</td>
      <td id="T_8a1c2_row9_col2" class="data row9 col2" >0.84</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row10" class="row_heading level1 row10" >public holiday</th>
      <td id="T_8a1c2_row10_col0" class="data row10 col0" >1.02</td>
      <td id="T_8a1c2_row10_col1" class="data row10 col1" >0.91</td>
      <td id="T_8a1c2_row10_col2" class="data row10 col2" >0.76</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row11" class="row_heading level1 row11" >school holiday</th>
      <td id="T_8a1c2_row11_col0" class="data row11 col0" >0.92</td>
      <td id="T_8a1c2_row11_col1" class="data row11 col1" >0.82</td>
      <td id="T_8a1c2_row11_col2" class="data row11 col2" >0.77</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level0_row12" class="row_heading level0 row12" rowspan="4">TiRex-2</th>
      <th id="T_8a1c2_level1_row12" class="row_heading level1 row12" >all weeks</th>
      <td id="T_8a1c2_row12_col0" class="data row12 col0" >0.91</td>
      <td id="T_8a1c2_row12_col1" class="data row12 col1" >0.91</td>
      <td id="T_8a1c2_row12_col2" class="data row12 col2" >0.91</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row13" class="row_heading level1 row13" >neither</th>
      <td id="T_8a1c2_row13_col0" class="data row13 col0" >0.90</td>
      <td id="T_8a1c2_row13_col1" class="data row13 col1" >0.90</td>
      <td id="T_8a1c2_row13_col2" class="data row13 col2" >0.90</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row14" class="row_heading level1 row14" >public holiday</th>
      <td id="T_8a1c2_row14_col0" class="data row14 col0" >0.98</td>
      <td id="T_8a1c2_row14_col1" class="data row14 col1" >0.98</td>
      <td id="T_8a1c2_row14_col2" class="data row14 col2" >0.98</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row15" class="row_heading level1 row15" >school holiday</th>
      <td id="T_8a1c2_row15_col0" class="data row15 col0" >0.94</td>
      <td id="T_8a1c2_row15_col1" class="data row15 col1" >0.94</td>
      <td id="T_8a1c2_row15_col2" class="data row15 col2" >0.94</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level0_row16" class="row_heading level0 row16" rowspan="4">TimesFM 3</th>
      <th id="T_8a1c2_level1_row16" class="row_heading level1 row16" >all weeks</th>
      <td id="T_8a1c2_row16_col0" class="data row16 col0" >0.93</td>
      <td id="T_8a1c2_row16_col1" class="data row16 col1" >0.96</td>
      <td id="T_8a1c2_row16_col2" class="data row16 col2" >0.85</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row17" class="row_heading level1 row17" >neither</th>
      <td id="T_8a1c2_row17_col0" class="data row17 col0" >0.82</td>
      <td id="T_8a1c2_row17_col1" class="data row17 col1" >0.82</td>
      <td id="T_8a1c2_row17_col2" class="data row17 col2" >0.79</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row18" class="row_heading level1 row18" >public holiday</th>
      <td id="T_8a1c2_row18_col0" class="data row18 col0" >0.95</td>
      <td id="T_8a1c2_row18_col1" class="data row18 col1" >1.06</td>
      <td id="T_8a1c2_row18_col2" class="data row18 col2" >0.79</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row19" class="row_heading level1 row19" >school holiday</th>
      <td id="T_8a1c2_row19_col0" class="data row19 col0" >1.17</td>
      <td id="T_8a1c2_row19_col1" class="data row19 col1" >1.23</td>
      <td id="T_8a1c2_row19_col2" class="data row19 col2" >0.97</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level0_row20" class="row_heading level0 row20" rowspan="4">TimesFM 3 + calendar</th>
      <th id="T_8a1c2_level1_row20" class="row_heading level1 row20" >all weeks</th>
      <td id="T_8a1c2_row20_col0" class="data row20 col0" >0.92</td>
      <td id="T_8a1c2_row20_col1" class="data row20 col1" >0.91</td>
      <td id="T_8a1c2_row20_col2" class="data row20 col2" >0.79</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row21" class="row_heading level1 row21" >neither</th>
      <td id="T_8a1c2_row21_col0" class="data row21 col0" >0.83</td>
      <td id="T_8a1c2_row21_col1" class="data row21 col1" >0.79</td>
      <td id="T_8a1c2_row21_col2" class="data row21 col2" >0.75</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row22" class="row_heading level1 row22" >public holiday</th>
      <td id="T_8a1c2_row22_col0" class="data row22 col0" >0.94</td>
      <td id="T_8a1c2_row22_col1" class="data row22 col1" >1.00</td>
      <td id="T_8a1c2_row22_col2" class="data row22 col2" >0.74</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row23" class="row_heading level1 row23" >school holiday</th>
      <td id="T_8a1c2_row23_col0" class="data row23 col0" >1.12</td>
      <td id="T_8a1c2_row23_col1" class="data row23 col1" >1.16</td>
      <td id="T_8a1c2_row23_col2" class="data row23 col2" >0.87</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level0_row24" class="row_heading level0 row24" rowspan="4">Timestral</th>
      <th id="T_8a1c2_level1_row24" class="row_heading level1 row24" >all weeks</th>
      <td id="T_8a1c2_row24_col0" class="data row24 col0" >0.85</td>
      <td id="T_8a1c2_row24_col1" class="data row24 col1" >0.85</td>
      <td id="T_8a1c2_row24_col2" class="data row24 col2" >0.75</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row25" class="row_heading level1 row25" >neither</th>
      <td id="T_8a1c2_row25_col0" class="data row25 col0" >0.84</td>
      <td id="T_8a1c2_row25_col1" class="data row25 col1" >0.81</td>
      <td id="T_8a1c2_row25_col2" class="data row25 col2" >0.73</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row26" class="row_heading level1 row26" >public holiday</th>
      <td id="T_8a1c2_row26_col0" class="data row26 col0" >0.98</td>
      <td id="T_8a1c2_row26_col1" class="data row26 col1" >0.97</td>
      <td id="T_8a1c2_row26_col2" class="data row26 col2" >0.81</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row27" class="row_heading level1 row27" >school holiday</th>
      <td id="T_8a1c2_row27_col0" class="data row27 col0" >0.89</td>
      <td id="T_8a1c2_row27_col1" class="data row27 col1" >0.91</td>
      <td id="T_8a1c2_row27_col2" class="data row27 col2" >0.75</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level0_row28" class="row_heading level0 row28" rowspan="4">t0</th>
      <th id="T_8a1c2_level1_row28" class="row_heading level1 row28" >all weeks</th>
      <td id="T_8a1c2_row28_col0" class="data row28 col0" >0.87</td>
      <td id="T_8a1c2_row28_col1" class="data row28 col1" >0.86</td>
      <td id="T_8a1c2_row28_col2" class="data row28 col2" >0.87</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row29" class="row_heading level1 row29" >neither</th>
      <td id="T_8a1c2_row29_col0" class="data row29 col0" >0.83</td>
      <td id="T_8a1c2_row29_col1" class="data row29 col1" >0.81</td>
      <td id="T_8a1c2_row29_col2" class="data row29 col2" >0.80</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row30" class="row_heading level1 row30" >public holiday</th>
      <td id="T_8a1c2_row30_col0" class="data row30 col0" >1.06</td>
      <td id="T_8a1c2_row30_col1" class="data row30 col1" >1.04</td>
      <td id="T_8a1c2_row30_col2" class="data row30 col2" >1.02</td>
    </tr>
    <tr>
      <th id="T_8a1c2_level1_row31" class="row_heading level1 row31" >school holiday</th>
      <td id="T_8a1c2_row31_col0" class="data row31 col0" >0.93</td>
      <td id="T_8a1c2_row31_col1" class="data row31 col1" >0.95</td>
      <td id="T_8a1c2_row31_col2" class="data row31 col2" >0.98</td>
    </tr>
  </tbody>
</table>


</div>

--

<!-- .slide: class="nb-result" -->

# [§10](nb:10-a-year-and-more-of-history) A year and more of history

@img[height=440px, center]{img/nb/s10_1.svg}
