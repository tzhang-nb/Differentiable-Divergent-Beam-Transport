# Table 1. Experimental configuration

<!-- Three-line table: top rule, header rule, and bottom rule. -->
<table style="border-collapse: collapse; width: 100%; border: none; border-top: 2px solid #000; border-bottom: 2px solid #000; color: #000; background: #fff;">
  <colgroup>
<col style="width: 27.50%;">
<col style="width: 72.50%;">
</colgroup>
  <thead>
    <tr>
      <th scope="col" style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff; border-bottom: 1px solid #000; font-weight: bold;">Parameter</th>
      <th scope="col" style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff; border-bottom: 1px solid #000; font-weight: bold;">Configuration</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th colspan="2" scope="rowgroup" style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff; font-weight: bold;">Geometry and phantom</th>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Main phantom cases</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">256 mm cube, 1 mm isotropic grid: homogeneous-water and project-defined layered phantom cases</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Primary patient grid</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">256³ voxel centers; 1 mm isotropic</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Beam geometry</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Finite source; SAD = 850 mm; beam angle = 0° for main transport; rotated beams are included in geometry regression checks</td>
    </tr>
    <tr>
      <th colspan="2" scope="rowgroup" style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff; font-weight: bold;">Project-selected BEV sampling</th>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Transverse sampling</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">64 × 64 centers; ±160 mm edges; 5 mm spacing</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Radial sampling</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">350 centers; r edges: 700–1050 mm; 1 mm spacing</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Density quadrature</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Forward transport depth integration: maximum 0.50 mm steps; direct reference uses analytic depth</td>
    </tr>
    <tr>
      <th colspan="2" scope="rowgroup" style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff; font-weight: bold;">Interpolation and lab TMR</th>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Density reconstruction</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Trilinear; border extension inside, zero outside; align_corners=False</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">BEV resampling</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Trilinear; zero padding + support mask; align_corners=False</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">TMR data</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Lab 6X; 300 nodes; depth: 0–598 mm; 2 mm spacing</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">TMR lookup</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Piecewise linear; original scale; out-of-range error</td>
    </tr>
    <tr>
      <th colspan="2" scope="rowgroup" style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff; font-weight: bold;">Main transport: fluence and reference</th>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Prescribed fluence</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Relative-amplitude analytic maps in a 20 × 20 cm² square field, sampled on the BEV grid: (1) a defined radial cone field; (2) a modulated fluence field according to cos²(πR/20), R in mm. Formula peak = 1</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Dose reference</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Direct evaluation at each patient-grid voxel center: D(P) = a(P)c(r̂(P))f(u(P),v(P))</td>
    </tr>
    <tr>
      <th colspan="2" scope="rowgroup" style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff; font-weight: bold;">Numerical implementation</th>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Precision</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">CPU float64; TMR file: float32</td>
    </tr>
    <tr>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Fluence fitting</td>
      <td style="border: none; padding: 9px 12px; text-align: left; vertical-align: top; color: #000; background: #fff;">Not yet implemented</td>
    </tr>
  </tbody>
</table>

The main dose results use the 256³ patient grid with homogeneous-water and project-defined layered phantom cases. The former 40³ single-slab phantom is retained only for lightweight analytic unit tests. The geometry module and transport runner use SAD = 850 mm; BEV bounds and sampling are project-selected numerical settings, not specified by the cited paper. The direct reference evaluates the analytic fluence formula at the same patient voxel centers as the transport output. The Fig. 6-inspired cone profile is only a reproducible approximation because the article does not publish that map's exact formula. Circular-field experiments inspired by FCBB Figs. 9–10 are outside this table.
