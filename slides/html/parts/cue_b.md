<!-- .slide: class="nb-cue" -->

<div class="play">▶</div>

## Now, in practice

[Notebook 01-forecasting, §4–5](nb:4-producing-the-horizon-autoregressive-or-direct): decoding on the bikes, and the patch-size question

@tiny{@muted{Results of the notebook run below ↓}}

--

<!-- .slide: class="nb-result" -->

# [§4](nb:4-producing-the-horizon-autoregressive-or-direct) Producing the horizon: autoregressive or direct

<div class="nb-table">

<style type="text/css">
#T_39759_row0_col0, #T_39759_row0_col1 {
  font-weight: bold;
  color: #1f6f50;
}
</style>
<table id="T_39759">
  <thead>
    <tr>
      <th class="blank level0" >&nbsp;</th>
      <th id="T_39759_level0_col0" class="col_heading level0 col0" >MASE</th>
      <th id="T_39759_level0_col1" class="col_heading level0 col1" >WQL</th>
      <th id="T_39759_level0_col2" class="col_heading level0 col2" >coverage</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th id="T_39759_level0_row0" class="row_heading level0 row0" >direct</th>
      <td id="T_39759_row0_col0" class="data row0 col0" >0.948</td>
      <td id="T_39759_row0_col1" class="data row0 col1" >0.159</td>
      <td id="T_39759_row0_col2" class="data row0 col2" >0.702</td>
    </tr>
    <tr>
      <th id="T_39759_level0_row1" class="row_heading level0 row1" >rollout by 64</th>
      <td id="T_39759_row1_col0" class="data row1 col0" >0.963</td>
      <td id="T_39759_row1_col1" class="data row1 col1" >0.175</td>
      <td id="T_39759_row1_col2" class="data row1 col2" >0.443</td>
    </tr>
    <tr>
      <th id="T_39759_level0_row2" class="row_heading level0 row2" >rollout by 32</th>
      <td id="T_39759_row2_col0" class="data row2 col0" >0.960</td>
      <td id="T_39759_row2_col1" class="data row2 col1" >0.177</td>
      <td id="T_39759_row2_col2" class="data row2 col2" >0.390</td>
    </tr>
    <tr>
      <th id="T_39759_level0_row3" class="row_heading level0 row3" >rollout by 8</th>
      <td id="T_39759_row3_col0" class="data row3 col0" >0.977</td>
      <td id="T_39759_row3_col1" class="data row3 col1" >0.185</td>
      <td id="T_39759_row3_col2" class="data row3 col2" >0.326</td>
    </tr>
  </tbody>
</table>


</div>

@img[height=280px, center]{img/nb/s04_1.svg}
