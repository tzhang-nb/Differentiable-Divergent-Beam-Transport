# Figure 1. Geometry and forward/backward operators

(a) A v=0 slice illustrates a three-dimensional divergent-beam coordinate system. Rays from the point source S are labeled by their intersections P0(u,v) with the BEV plane through isocenter O. The radial coordinate r measures source-to-point distance; r0 is source-to-reference-plane-intersection distance and s is the source-to-isocenter distance. BEV samples follow divergent rays, while patient samples occupy a Cartesian grid. The full three-dimensional volume measure is dV = J du dv dr, with J = s r^2/r0^3 = 1/a. Geometry and sample spacing are schematic, not to scale.

(b) Relative density is integrated from patient entry to the calculation point to obtain water-equivalent depth. A laboratory-supplied measured TMR table is interpolated at that depth. Its response c is combined with the geometric factor a to obtain q = a c(rhat). The coefficients can be precomputed when geometry and density are fixed. This diagram does not depict measured TMR values or claim that the full transport implementation has been completed.

(c) The discrete forward map is B_h = R_h T_h. Transport broadcasts each fluence coefficient along its ray and multiplies by q; trilinear gather resamples the BEV field onto the patient grid. For a patient-grid output sensitivity y, the exact Euclidean transpose is B_h^T y = T_h^T R_h^T y. The resampling transpose scatters and accumulates using the same forward interpolation weights, support, and boundary rules; the transport transpose multiplies by q and sums over radial samples. A volume-weighted loss already contributes its volume weights to y through the loss derivative. The weighted adjoint under separate area and volume inner products is M_f^{-1} B_h^T M_D and is distinguished from the array transpose shown here. All forward and transpose relations refer to the same fixed discretization.

The diagram describes the project model and planned operators, rather than evidence of completed dose/adjoint verification. Output is a relative-dose surrogate without lateral convolution.

Source: project brief, sections 2, 3A-B, and 9; geometry follows Lu (2010), NVBB section 3.1 and Appendix A.

Reproduce from the Geometry directory: `python create_figure_1.py`.
