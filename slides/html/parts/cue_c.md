<!-- .slide: class="nb-cue" -->

<div class="play">▶</div>

## Now, in practice

[Notebook 01-forecasting, §6–10](nb:6-multivariate-both-directions-of-a-street): covariates, other sites, long history

@tiny{@muted{Results of the notebook run below ↓}}

--

<!-- .slide: class="nb-result" -->

# [§6](nb:6-multivariate-both-directions-of-a-street) Multivariate: both directions of a street, over 10 streets

@cols[1fr 1fr]{
@img[height=400px, center]{img/nb/s06_0.svg}
}{
<div class="nb-table">

<style type="text/css">
#T_d6092_row4_col0, #T_d6092_row4_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_d6092">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_d6092_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_d6092_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_d6092_level0_col2" class="col_heading level0 col2" >coverage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_d6092_level0_row0" class="row_heading level0 row0" rowspan="2">t0</th>
      <th id="T_d6092_level1_row0" class="row_heading level1 row0" >independent</th>
      <td id="T_d6092_row0_col0" class="data row0 col0" >0.927</td>
      <td id="T_d6092_row0_col1" class="data row0 col1" >0.180</td>
      <td id="T_d6092_row0_col2" class="data row0 col2" >0.719</td>
    </tr>
    <tr>
      <th id="T_d6092_level1_row1" class="row_heading level1 row1" >joint</th>
      <td id="T_d6092_row1_col0" class="data row1 col0" >0.930</td>
      <td id="T_d6092_row1_col1" class="data row1 col1" >0.181</td>
      <td id="T_d6092_row1_col2" class="data row1 col2" >0.727</td>
    </tr>
    <tr>
      <th id="T_d6092_level0_row2" class="row_heading level0 row2" rowspan="2">Chronos-2</th>
      <th id="T_d6092_level1_row2" class="row_heading level1 row2" >independent</th>
      <td id="T_d6092_row2_col0" class="data row2 col0" >0.947</td>
      <td id="T_d6092_row2_col1" class="data row2 col1" >0.184</td>
      <td id="T_d6092_row2_col2" class="data row2 col2" >0.682</td>
    </tr>
    <tr>
      <th id="T_d6092_level1_row3" class="row_heading level1 row3" >joint</th>
      <td id="T_d6092_row3_col0" class="data row3 col0" >0.944</td>
      <td id="T_d6092_row3_col1" class="data row3 col1" >0.183</td>
      <td id="T_d6092_row3_col2" class="data row3 col2" >0.688</td>
    </tr>
    <tr>
      <th id="T_d6092_level0_row4" class="row_heading level0 row4" rowspan="2">Chronos-3</th>
      <th id="T_d6092_level1_row4" class="row_heading level1 row4" >independent</th>
      <td id="T_d6092_row4_col0" class="data row4 col0" >0.910</td>
      <td id="T_d6092_row4_col1" class="data row4 col1" >0.174</td>
      <td id="T_d6092_row4_col2" class="data row4 col2" >0.814</td>
    </tr>
    <tr>
      <th id="T_d6092_level1_row5" class="row_heading level1 row5" >joint</th>
      <td id="T_d6092_row5_col0" class="data row5 col0" >0.915</td>
      <td id="T_d6092_row5_col1" class="data row5 col1" >0.174</td>
      <td id="T_d6092_row5_col2" class="data row5 col2" >0.777</td>
    </tr>
    <tr>
      <th id="T_d6092_level0_row6" class="row_heading level0 row6" rowspan="2">Timestral</th>
      <th id="T_d6092_level1_row6" class="row_heading level1 row6" >independent</th>
      <td id="T_d6092_row6_col0" class="data row6 col0" >0.943</td>
      <td id="T_d6092_row6_col1" class="data row6 col1" >0.180</td>
      <td id="T_d6092_row6_col2" class="data row6 col2" >0.781</td>
    </tr>
    <tr>
      <th id="T_d6092_level1_row7" class="row_heading level1 row7" >joint</th>
      <td id="T_d6092_row7_col0" class="data row7 col0" >0.940</td>
      <td id="T_d6092_row7_col1" class="data row7 col1" >0.180</td>
      <td id="T_d6092_row7_col2" class="data row7 col2" >0.779</td>
    </tr>
  </tbody>
</table>


</div>
}

--

<!-- .slide: class="nb-result" -->

# [§7](nb:7-covariates-known-in-advance-the-calendar) Covariates known in advance: the calendar

@img[height=440px, center]{img/nb/s07_0.svg}

--

<!-- .slide: class="nb-result" -->

# [§7](nb:7-covariates-known-in-advance-the-calendar) Covariates known in advance: the calendar

<div class="nb-table long">

<style type="text/css">
#T_99391_row2_col2, #T_99391_row2_col4, #T_99391_row5_col5, #T_99391_row8_col3, #T_99391_row10_col1, #T_99391_row11_col0 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_99391">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_99391_level0_col0" class="col_heading level0 col0" colspan="3">1h, 2048 steps</th>
      <th id="T_99391_level0_col3" class="col_heading level0 col3" colspan="3">4h, 2048 steps</th>
    </tr>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level1" >&nbsp;</th>
      <th id="T_99391_level1_col0" class="col_heading level1 col0" >public holiday</th>
      <th id="T_99391_level1_col1" class="col_heading level1 col1" >school holiday</th>
      <th id="T_99391_level1_col2" class="col_heading level1 col2" >neither</th>
      <th id="T_99391_level1_col3" class="col_heading level1 col3" >public holiday</th>
      <th id="T_99391_level1_col4" class="col_heading level1 col4" >school holiday</th>
      <th id="T_99391_level1_col5" class="col_heading level1 col5" >neither</th>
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
      <th id="T_99391_level0_row0" class="row_heading level0 row0" rowspan="3">Chronos-2</th>
      <th id="T_99391_level1_row0" class="row_heading level1 row0" >none</th>
      <td id="T_99391_row0_col0" class="data row0 col0" >1.02</td>
      <td id="T_99391_row0_col1" class="data row0 col1" >0.92</td>
      <td id="T_99391_row0_col2" class="data row0 col2" >0.86</td>
      <td id="T_99391_row0_col3" class="data row0 col3" >1.01</td>
      <td id="T_99391_row0_col4" class="data row0 col4" >0.79</td>
      <td id="T_99391_row0_col5" class="data row0 col5" >0.83</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row1" class="row_heading level1 row1" >public holidays</th>
      <td id="T_99391_row1_col0" class="data row1 col0" >0.97</td>
      <td id="T_99391_row1_col1" class="data row1 col1" >0.96</td>
      <td id="T_99391_row1_col2" class="data row1 col2" >0.80</td>
      <td id="T_99391_row1_col3" class="data row1 col3" >0.98</td>
      <td id="T_99391_row1_col4" class="data row1 col4" >0.79</td>
      <td id="T_99391_row1_col5" class="data row1 col5" >0.87</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row2" class="row_heading level1 row2" >+ school holidays</th>
      <td id="T_99391_row2_col0" class="data row2 col0" >0.95</td>
      <td id="T_99391_row2_col1" class="data row2 col1" >0.95</td>
      <td id="T_99391_row2_col2" class="data row2 col2" >0.79</td>
      <td id="T_99391_row2_col3" class="data row2 col3" >0.98</td>
      <td id="T_99391_row2_col4" class="data row2 col4" >0.78</td>
      <td id="T_99391_row2_col5" class="data row2 col5" >0.82</td>
    </tr>
    <tr>
      <th id="T_99391_level0_row3" class="row_heading level0 row3" rowspan="3">Chronos-3</th>
      <th id="T_99391_level1_row3" class="row_heading level1 row3" >none</th>
      <td id="T_99391_row3_col0" class="data row3 col0" >1.02</td>
      <td id="T_99391_row3_col1" class="data row3 col1" >0.96</td>
      <td id="T_99391_row3_col2" class="data row3 col2" >0.82</td>
      <td id="T_99391_row3_col3" class="data row3 col3" >1.03</td>
      <td id="T_99391_row3_col4" class="data row3 col4" >0.89</td>
      <td id="T_99391_row3_col5" class="data row3 col5" >0.76</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row4" class="row_heading level1 row4" >public holidays</th>
      <td id="T_99391_row4_col0" class="data row4 col0" >0.95</td>
      <td id="T_99391_row4_col1" class="data row4 col1" >0.91</td>
      <td id="T_99391_row4_col2" class="data row4 col2" >0.81</td>
      <td id="T_99391_row4_col3" class="data row4 col3" >1.00</td>
      <td id="T_99391_row4_col4" class="data row4 col4" >0.89</td>
      <td id="T_99391_row4_col5" class="data row4 col5" >0.75</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row5" class="row_heading level1 row5" >+ school holidays</th>
      <td id="T_99391_row5_col0" class="data row5 col0" >0.92</td>
      <td id="T_99391_row5_col1" class="data row5 col1" >0.89</td>
      <td id="T_99391_row5_col2" class="data row5 col2" >0.80</td>
      <td id="T_99391_row5_col3" class="data row5 col3" >0.96</td>
      <td id="T_99391_row5_col4" class="data row5 col4" >0.85</td>
      <td id="T_99391_row5_col5" class="data row5 col5" >0.72</td>
    </tr>
    <tr>
      <th id="T_99391_level0_row6" class="row_heading level0 row6" rowspan="3">TabICL</th>
      <th id="T_99391_level1_row6" class="row_heading level1 row6" >none</th>
      <td id="T_99391_row6_col0" class="data row6 col0" >1.14</td>
      <td id="T_99391_row6_col1" class="data row6 col1" >0.93</td>
      <td id="T_99391_row6_col2" class="data row6 col2" >1.11</td>
      <td id="T_99391_row6_col3" class="data row6 col3" >1.00</td>
      <td id="T_99391_row6_col4" class="data row6 col4" >1.02</td>
      <td id="T_99391_row6_col5" class="data row6 col5" >0.85</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row7" class="row_heading level1 row7" >public holidays</th>
      <td id="T_99391_row7_col0" class="data row7 col0" >1.04</td>
      <td id="T_99391_row7_col1" class="data row7 col1" >0.90</td>
      <td id="T_99391_row7_col2" class="data row7 col2" >1.02</td>
      <td id="T_99391_row7_col3" class="data row7 col3" >0.97</td>
      <td id="T_99391_row7_col4" class="data row7 col4" >0.93</td>
      <td id="T_99391_row7_col5" class="data row7 col5" >0.82</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row8" class="row_heading level1 row8" >+ school holidays</th>
      <td id="T_99391_row8_col0" class="data row8 col0" >1.02</td>
      <td id="T_99391_row8_col1" class="data row8 col1" >0.92</td>
      <td id="T_99391_row8_col2" class="data row8 col2" >0.99</td>
      <td id="T_99391_row8_col3" class="data row8 col3" >0.82</td>
      <td id="T_99391_row8_col4" class="data row8 col4" >0.83</td>
      <td id="T_99391_row8_col5" class="data row8 col5" >0.78</td>
    </tr>
    <tr>
      <th id="T_99391_level0_row9" class="row_heading level0 row9" rowspan="3">Timestral</th>
      <th id="T_99391_level1_row9" class="row_heading level1 row9" >none</th>
      <td id="T_99391_row9_col0" class="data row9 col0" >0.98</td>
      <td id="T_99391_row9_col1" class="data row9 col1" >0.89</td>
      <td id="T_99391_row9_col2" class="data row9 col2" >0.84</td>
      <td id="T_99391_row9_col3" class="data row9 col3" >1.02</td>
      <td id="T_99391_row9_col4" class="data row9 col4" >0.86</td>
      <td id="T_99391_row9_col5" class="data row9 col5" >0.78</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row10" class="row_heading level1 row10" >public holidays</th>
      <td id="T_99391_row10_col0" class="data row10 col0" >0.88</td>
      <td id="T_99391_row10_col1" class="data row10 col1" >0.85</td>
      <td id="T_99391_row10_col2" class="data row10 col2" >0.83</td>
      <td id="T_99391_row10_col3" class="data row10 col3" >0.96</td>
      <td id="T_99391_row10_col4" class="data row10 col4" >0.84</td>
      <td id="T_99391_row10_col5" class="data row10 col5" >0.79</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row11" class="row_heading level1 row11" >+ school holidays</th>
      <td id="T_99391_row11_col0" class="data row11 col0" >0.86</td>
      <td id="T_99391_row11_col1" class="data row11 col1" >0.88</td>
      <td id="T_99391_row11_col2" class="data row11 col2" >0.81</td>
      <td id="T_99391_row11_col3" class="data row11 col3" >0.91</td>
      <td id="T_99391_row11_col4" class="data row11 col4" >0.82</td>
      <td id="T_99391_row11_col5" class="data row11 col5" >0.75</td>
    </tr>
    <tr>
      <th id="T_99391_level0_row12" class="row_heading level0 row12" rowspan="3">t0</th>
      <th id="T_99391_level1_row12" class="row_heading level1 row12" >none</th>
      <td id="T_99391_row12_col0" class="data row12 col0" >1.06</td>
      <td id="T_99391_row12_col1" class="data row12 col1" >0.93</td>
      <td id="T_99391_row12_col2" class="data row12 col2" >0.83</td>
      <td id="T_99391_row12_col3" class="data row12 col3" >1.02</td>
      <td id="T_99391_row12_col4" class="data row12 col4" >0.84</td>
      <td id="T_99391_row12_col5" class="data row12 col5" >0.81</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row13" class="row_heading level1 row13" >public holidays</th>
      <td id="T_99391_row13_col0" class="data row13 col0" >1.02</td>
      <td id="T_99391_row13_col1" class="data row13 col1" >0.98</td>
      <td id="T_99391_row13_col2" class="data row13 col2" >0.83</td>
      <td id="T_99391_row13_col3" class="data row13 col3" >0.97</td>
      <td id="T_99391_row13_col4" class="data row13 col4" >0.80</td>
      <td id="T_99391_row13_col5" class="data row13 col5" >0.84</td>
    </tr>
    <tr>
      <th id="T_99391_level1_row14" class="row_heading level1 row14" >+ school holidays</th>
      <td id="T_99391_row14_col0" class="data row14 col0" >1.00</td>
      <td id="T_99391_row14_col1" class="data row14 col1" >0.99</td>
      <td id="T_99391_row14_col2" class="data row14 col2" >0.81</td>
      <td id="T_99391_row14_col3" class="data row14 col3" >0.88</td>
      <td id="T_99391_row14_col4" class="data row14 col4" >0.79</td>
      <td id="T_99391_row14_col5" class="data row14 col5" >0.77</td>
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

# [§8](nb:8-covariates-known-only-in-the-past-the-weather) Covariates known only in the past: the weather, over 10 streets

<div class="nb-table">

<style type="text/css">
#T_9037d_row8_col0, #T_9037d_row8_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_9037d">
  <thead>
    <tr>
      <th class="blank" >&nbsp;</th>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_9037d_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_9037d_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_9037d_level0_col2" class="col_heading level0 col2" >coverage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_9037d_level0_row0" class="row_heading level0 row0" rowspan="3">t0</th>
      <th id="T_9037d_level1_row0" class="row_heading level1 row0" >calendar</th>
      <td id="T_9037d_row0_col0" class="data row0 col0" >0.902</td>
      <td id="T_9037d_row0_col1" class="data row0 col1" >0.172</td>
      <td id="T_9037d_row0_col2" class="data row0 col2" >0.778</td>
    </tr>
    <tr>
      <th id="T_9037d_level1_row1" class="row_heading level1 row1" >calendar + past weather</th>
      <td id="T_9037d_row1_col0" class="data row1 col0" >0.883</td>
      <td id="T_9037d_row1_col1" class="data row1 col1" >0.168</td>
      <td id="T_9037d_row1_col2" class="data row1 col2" >0.795</td>
    </tr>
    <tr>
      <th id="T_9037d_level1_row2" class="row_heading level1 row2" >calendar + observed future weather (leakage)</th>
      <td id="T_9037d_row2_col0" class="data row2 col0" >0.831</td>
      <td id="T_9037d_row2_col1" class="data row2 col1" >0.159</td>
      <td id="T_9037d_row2_col2" class="data row2 col2" >0.767</td>
    </tr>
    <tr>
      <th id="T_9037d_level0_row3" class="row_heading level0 row3" rowspan="3">Chronos-2</th>
      <th id="T_9037d_level1_row3" class="row_heading level1 row3" >calendar</th>
      <td id="T_9037d_row3_col0" class="data row3 col0" >0.898</td>
      <td id="T_9037d_row3_col1" class="data row3 col1" >0.169</td>
      <td id="T_9037d_row3_col2" class="data row3 col2" >0.757</td>
    </tr>
    <tr>
      <th id="T_9037d_level1_row4" class="row_heading level1 row4" >calendar + past weather</th>
      <td id="T_9037d_row4_col0" class="data row4 col0" >0.898</td>
      <td id="T_9037d_row4_col1" class="data row4 col1" >0.169</td>
      <td id="T_9037d_row4_col2" class="data row4 col2" >0.750</td>
    </tr>
    <tr>
      <th id="T_9037d_level1_row5" class="row_heading level1 row5" >calendar + observed future weather (leakage)</th>
      <td id="T_9037d_row5_col0" class="data row5 col0" >0.847</td>
      <td id="T_9037d_row5_col1" class="data row5 col1" >0.160</td>
      <td id="T_9037d_row5_col2" class="data row5 col2" >0.735</td>
    </tr>
    <tr>
      <th id="T_9037d_level0_row6" class="row_heading level0 row6" rowspan="3">Chronos-3</th>
      <th id="T_9037d_level1_row6" class="row_heading level1 row6" >calendar</th>
      <td id="T_9037d_row6_col0" class="data row6 col0" >0.877</td>
      <td id="T_9037d_row6_col1" class="data row6 col1" >0.165</td>
      <td id="T_9037d_row6_col2" class="data row6 col2" >0.792</td>
    </tr>
    <tr>
      <th id="T_9037d_level1_row7" class="row_heading level1 row7" >calendar + past weather</th>
      <td id="T_9037d_row7_col0" class="data row7 col0" >0.868</td>
      <td id="T_9037d_row7_col1" class="data row7 col1" >0.163</td>
      <td id="T_9037d_row7_col2" class="data row7 col2" >0.791</td>
    </tr>
    <tr>
      <th id="T_9037d_level1_row8" class="row_heading level1 row8" >calendar + observed future weather (leakage)</th>
      <td id="T_9037d_row8_col0" class="data row8 col0" >0.774</td>
      <td id="T_9037d_row8_col1" class="data row8 col1" >0.145</td>
      <td id="T_9037d_row8_col2" class="data row8 col2" >0.786</td>
    </tr>
    <tr>
      <th id="T_9037d_level0_row9" class="row_heading level0 row9" rowspan="3">Timestral</th>
      <th id="T_9037d_level1_row9" class="row_heading level1 row9" >calendar</th>
      <td id="T_9037d_row9_col0" class="data row9 col0" >0.890</td>
      <td id="T_9037d_row9_col1" class="data row9 col1" >0.169</td>
      <td id="T_9037d_row9_col2" class="data row9 col2" >0.788</td>
    </tr>
    <tr>
      <th id="T_9037d_level1_row10" class="row_heading level1 row10" >calendar + past weather</th>
      <td id="T_9037d_row10_col0" class="data row10 col0" >0.869</td>
      <td id="T_9037d_row10_col1" class="data row10 col1" >0.165</td>
      <td id="T_9037d_row10_col2" class="data row10 col2" >0.778</td>
    </tr>
    <tr>
      <th id="T_9037d_level1_row11" class="row_heading level1 row11" >calendar + observed future weather (leakage)</th>
      <td id="T_9037d_row11_col0" class="data row11 col0" >0.818</td>
      <td id="T_9037d_row11_col1" class="data row11 col1" >0.155</td>
      <td id="T_9037d_row11_col2" class="data row11 col2" >0.761</td>
    </tr>
  </tbody>
</table>


</div>

--

<!-- .slide: class="nb-result" -->

# [§9](nb:9-many-sites-every-counter-of-paris) Many sites: every counter of Paris

@cols[1fr 1fr]{
<div class="nb-table">

<style type="text/css">
#T_5f9ee_row5_col0, #T_5f9ee_row5_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_5f9ee">
  <thead>
    <tr>
      <th class="index_name level0" >context length</th>
      <th id="T_5f9ee_level0_col0" class="col_heading level0 col0" >168</th>
      <th id="T_5f9ee_level0_col1" class="col_heading level0 col1" >2048</th>
    </tr>
    <tr>
      <th class="index_name level0" >model</th>
      <th class="blank col0" >&nbsp;</th>
      <th class="blank col1" >&nbsp;</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_5f9ee_level0_row0" class="row_heading level0 row0" >Chronos-2</th>
      <td id="T_5f9ee_row0_col0" class="data row0 col0" >1.079</td>
      <td id="T_5f9ee_row0_col1" class="data row0 col1" >0.962</td>
    </tr>
    <tr>
      <th id="T_5f9ee_level0_row1" class="row_heading level0 row1" >Chronos-2, cross-learning</th>
      <td id="T_5f9ee_row1_col0" class="data row1 col0" >1.072</td>
      <td id="T_5f9ee_row1_col1" class="data row1 col1" >0.941</td>
    </tr>
    <tr>
      <th id="T_5f9ee_level0_row2" class="row_heading level0 row2" >Chronos-3</th>
      <td id="T_5f9ee_row2_col0" class="data row2 col0" >1.054</td>
      <td id="T_5f9ee_row2_col1" class="data row2 col1" >0.978</td>
    </tr>
    <tr>
      <th id="T_5f9ee_level0_row3" class="row_heading level0 row3" >Chronos-3, cross-learning</th>
      <td id="T_5f9ee_row3_col0" class="data row3 col0" >1.056</td>
      <td id="T_5f9ee_row3_col1" class="data row3 col1" >0.970</td>
    </tr>
    <tr>
      <th id="T_5f9ee_level0_row4" class="row_heading level0 row4" >Seasonal naive</th>
      <td id="T_5f9ee_row4_col0" class="data row4 col0" >1.155</td>
      <td id="T_5f9ee_row4_col1" class="data row4 col1" >1.155</td>
    </tr>
    <tr>
      <th id="T_5f9ee_level0_row5" class="row_heading level0 row5" >t0</th>
      <td id="T_5f9ee_row5_col0" class="data row5 col0" >1.004</td>
      <td id="T_5f9ee_row5_col1" class="data row5 col1" >0.919</td>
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

@img[height=440px, center]{img/nb/s10_1.svg}
