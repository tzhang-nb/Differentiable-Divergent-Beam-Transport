"""Independent discrete-backward tests; see README.md for reproduction.

The complete runner combines these 10 checks with the 60 shared forward and
geometry regression checks. Signed arrays are algebraic verification probes.
"""
import unittest
import torch
from adjoint import AdjointModel, UniformGrid, DTYPE, Beam, make_phantom, load_lab_tmr, sample_transpose

torch.set_num_threads(4)


class SamplingTransposeChecks(unittest.TestCase):
    """Exercise R^T independently, including edges, duplicate queries and chunks."""
    def test_noncubic_gather_transpose_matches_autograd(self):
        grid=UniformGrid.cell_centered([-3,-6,0],[3,6,8],(4,3,6))
        generator=torch.Generator().manual_seed(207)
        points=torch.rand((5,7,3),dtype=DTYPE,generator=generator)
        points=grid.lower_xyz-1+points*(grid.upper_xyz-grid.lower_xyz+2)
        points=points.expand(2,-1,-1,-1)  # Duplicate queries must accumulate.
        values=torch.randn(grid.shape_zyx,dtype=DTYPE,generator=generator,requires_grad=True)
        y=torch.randn(points.shape[:-1],dtype=DTYPE,generator=generator)
        auto=torch.autograd.grad((grid.sample(values,points,chunk_size=11)*y).sum(),values)[0]
        manual=sample_transpose(grid,y,points,chunk_size=13)
        torch.testing.assert_close(manual,auto,atol=2e-13,rtol=2e-13)

    def test_physical_edges_zero_padding_and_duplicate_accumulation(self):
        grid=UniformGrid.cell_centered([0,0,0],[4,6,8],(4,3,2))
        # A query at the lower corner has weight (1/2)^3 on center [0,0,0].
        # At/above the upper edge and below the lower edge the support mask is zero.
        points=torch.tensor([[0,0,0],[0,0,0],[4,3,4],[-1e-9,0,0]],dtype=DTYPE)
        result=sample_transpose(grid,torch.tensor([2.,3.,100.,100.],dtype=DTYPE),points)
        expected=torch.zeros(grid.shape_zyx,dtype=DTYPE)
        expected[0,0,0]=5/8
        torch.testing.assert_close(result,expected,atol=0,rtol=0)
        values=torch.ones(grid.shape_zyx,dtype=DTYPE,requires_grad=True)
        near_upper=torch.tensor([[4-1e-8,6-1e-8,8-1e-8]],dtype=DTYPE)
        auto=torch.autograd.grad(grid.sample(values,near_upper).sum(),values)[0]
        torch.testing.assert_close(sample_transpose(grid,torch.ones(1,dtype=DTYPE),near_upper),
                                   auto,atol=1e-14,rtol=1e-14)

    def test_empty_and_invalid_queries(self):
        grid=UniformGrid.cell_centered([0,0,0],[2,2,2],(2,2,2))
        empty=sample_transpose(grid,torch.empty(0,dtype=DTYPE),torch.empty((0,3),dtype=DTYPE))
        self.assertEqual(float(empty.abs().max()),0.)
        with self.assertRaises(ValueError):
            sample_transpose(grid,torch.ones(2,dtype=DTYPE),torch.zeros((3,3),dtype=DTYPE))
        with self.assertRaises(ValueError):
            sample_transpose(grid,torch.ones(1,dtype=DTYPE),torch.zeros((1,3),dtype=DTYPE),0)

class DiscreteTransposeChecks(unittest.TestCase):
    """Validate the same lab-table forward through independent backward paths."""
    @classmethod
    def setUpClass(cls):
        table,_=load_lab_tmr()
        cls.models=[]
        for slab,angle,edge in [(False,0.,24.),(False,23.,24.),(True,0.,24.),(False,0.,12.)]:
            phantom=make_phantom(slab,side_mm=40.,spacing_mm=5.)
            bev=UniformGrid.cell_centered([-edge,-edge,800],[edge,edge,900],(50,5,6))
            model=AdjointModel(Beam(rotation_deg=angle),phantom,table,bev,.5)
            cls.models.append(model)
        cls.matrices=[model.explicit_matrix() for model in cls.models]

    def test_three_way_signed_vjp(self):
        generator=torch.Generator().manual_seed(613)
        for model,matrix in zip(self.models,self.matrices):
            for probe in range(3):
                with self.subTest(angle=model.beam.rotation_deg,shape=model.fluence_shape,probe=probe):
                    f=torch.randn(model.fluence_shape,dtype=DTYPE,generator=generator,requires_grad=True)
                    y=torch.randn(model.patient_grid.shape_zyx,dtype=DTYPE,generator=generator)
                    auto=torch.autograd.grad((model.forward(f)*y).sum(),f)[0]
                    manual=model.backward_manual(y)
                    explicit=(matrix.T@y.reshape(-1)).reshape_as(f)
                    torch.testing.assert_close(manual,auto,atol=5e-12,rtol=5e-12)
                    torch.testing.assert_close(manual,explicit,atol=5e-12,rtol=5e-12)

    def test_matrix_forward_and_dot_identity(self):
        generator=torch.Generator().manual_seed(614)
        for model,matrix in zip(self.models,self.matrices):
            f=torch.randn(model.fluence_shape,dtype=DTYPE,generator=generator)
            y=torch.randn(model.patient_grid.shape_zyx,dtype=DTYPE,generator=generator)
            d=model.forward(f)
            torch.testing.assert_close(d.reshape(-1),matrix@f.reshape(-1),atol=5e-13,rtol=5e-13)
            lhs=(d*y).sum()
            rhs=(f*model.backward_manual(y)).sum()
            scale=d.norm()*y.norm()+f.norm()*model.backward_manual(y).norm()
            self.assertLess(float((lhs-rhs).abs()/scale),1e-13)

    def test_sparse_blocks_match_basis_column_matrix(self):
        """Independent physical-coordinate assembly must recover every tiny B entry."""
        for model,matrix in zip(self.models,self.matrices):
            rows=[]
            for first,block in model.explicit_sparse_blocks(block_rows=37):
                self.assertEqual(first,sum(len(row) for row in rows))
                rows.append(block.to_dense())
            sparse_matrix=torch.cat(rows)
            torch.testing.assert_close(sparse_matrix,matrix,atol=2e-13,rtol=2e-12)

    def test_sparse_blocks_forward_and_transpose_products(self):
        generator=torch.Generator().manual_seed(618)
        for model,matrix in zip(self.models,self.matrices):
            f=torch.randn((matrix.shape[1],1),dtype=DTYPE,generator=generator)
            y=torch.randn((matrix.shape[0],1),dtype=DTYPE,generator=generator)
            forward=torch.zeros_like(y)
            backward=torch.zeros_like(f)
            for first,block in model.explicit_sparse_blocks(block_rows=29):
                last=first+block.shape[0]
                forward[first:last]=torch.sparse.mm(block,f)
                backward+=torch.sparse.mm(block.transpose(0,1),y[first:last])
            torch.testing.assert_close(forward,matrix@f,atol=2e-12,rtol=2e-12)
            torch.testing.assert_close(backward,matrix.T@y,atol=2e-11,rtol=2e-12)

    def test_sparse_blocks_reject_invalid_block_size(self):
        for size in (0,-1,1.5):
            with self.assertRaises(ValueError):
                list(self.models[0].explicit_sparse_blocks(block_rows=size))

    def test_component_transposes(self):
        generator=torch.Generator().manual_seed(615)
        model=self.models[0]
        f=torch.randn(model.fluence_shape,dtype=DTYPE,generator=generator)
        z=torch.randn(model.bev_grid.shape_zyx,dtype=DTYPE,generator=generator)
        y=torch.randn(model.patient_grid.shape_zyx,dtype=DTYPE,generator=generator)
        torch.testing.assert_close((model.transport(f)*z).sum(),
                                   (f*model.transport_transpose(z)).sum(),atol=1e-12,rtol=1e-12)
        torch.testing.assert_close((model.resample(z)*y).sum(),
                                   (z*model.resample_transpose(y)).sum(),atol=1e-12,rtol=1e-12)

    def test_weighted_inner_product_identity(self):
        generator=torch.Generator().manual_seed(616)
        for model in self.models:
            f=torch.randn(model.fluence_shape,dtype=DTYPE,generator=generator)
            y=torch.randn(model.patient_grid.shape_zyx,dtype=DTYPE,generator=generator)
            volume=model.patient_grid.spacing_xyz.prod()
            area=model.bev_grid.spacing_xyz[:2].prod()
            lhs=volume*(model.forward(f)*y).sum()
            rhs=area*(f*model.weighted_adjoint(y)).sum()
            torch.testing.assert_close(lhs,rhs,atol=2e-10,rtol=1e-12)

    def test_volume_weighted_objective_directional_derivative(self):
        generator=torch.Generator().manual_seed(617)
        for model in self.models:
            f=torch.rand(model.fluence_shape,dtype=DTYPE,generator=generator,requires_grad=True)
            target=torch.rand(model.patient_grid.shape_zyx,dtype=DTYPE,generator=generator)
            direction=torch.randn(model.fluence_shape,dtype=DTYPE,generator=generator)
            direction=direction/direction.norm()
            volume=model.patient_grid.spacing_xyz.prod()
            lam=.03
            def objective(x):
                return .5*volume*((model.forward(x)-target)**2).sum()+.5*lam*(x*x).sum()
            manual=model.backward_manual(volume*(model.forward(f.detach())-target))+lam*f.detach()
            auto=torch.autograd.grad(objective(f),f)[0]
            torch.testing.assert_close(manual,auto,atol=2e-10,rtol=1e-12)
            step=1e-4
            finite=(objective(f.detach()+step*direction)-objective(f.detach()-step*direction))/(2*step)
            analytic=(manual*direction).sum()
            self.assertLess(float((finite-analytic).abs()/manual.norm()),1e-8)

    def test_localized_patient_probes(self):
        for model,matrix in zip(self.models,self.matrices):
            for index in [0,model.phantom.rho_rel.numel()//2,model.phantom.rho_rel.numel()-1]:
                y=torch.zeros(model.patient_grid.shape_zyx,dtype=DTYPE)
                y.reshape(-1)[index]=1
                torch.testing.assert_close(model.backward_manual(y).reshape(-1),matrix[index],
                                           atol=5e-13,rtol=5e-13)

    def test_zero_support_mask_and_input_guards(self):
        model=self.models[-1]
        y=torch.ones(model.patient_grid.shape_zyx,dtype=DTYPE)
        self.assertTrue((~model.bev_grid.inside(model.patient_bev)).any())
        y[model.bev_grid.inside(model.patient_bev)]=0
        self.assertEqual(float(model.backward_manual(y).abs().max()),0.)
        with self.assertRaises(ValueError):
            model.backward_manual(torch.ones((2,2,2),dtype=DTYPE))
        with self.assertRaises(ValueError):
            model.transport_transpose(torch.ones((2,2,2),dtype=DTYPE))
        with self.assertRaises(ValueError):
            model.explicit_matrix(max_entries=1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
