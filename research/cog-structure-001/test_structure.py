import copy
import io
import math
import unittest
import torch
from structure import paired_scan, product, parent, install, build

torch.set_num_threads(2)

class StructureTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(172)

    def test_serial_values_and_gradients(self):
        for diagonal in (False, True):
            z = torch.randn(2, 137, 8, dtype=torch.double, requires_grad=True)
            r = torch.rand(2, 137, 4, dtype=torch.double, requires_grad=True)
            theta = torch.randn(2, 137, 4, dtype=torch.double, requires_grad=True)
            initial = torch.randn(2, 8, dtype=torch.double, requires_grad=True)
            rho = r.repeat_interleave(2, -1)
            seq, end = paired_scan(z, rho, theta, initial, diagonal=diagonal)
            state = initial.unflatten(-1, (-1, 2)); outputs = []
            for t in range(z.shape[1]):
                rt, th = r[:, t], theta[:, t]
                if diagonal:
                    a = rt[..., None].pow(torch.stack(((th/math.pi).exp(), (-th/math.pi).exp()), -1))
                else:
                    a = rt[..., None]*torch.stack((th.cos(), th.sin()), -1)
                state = product(a, state, diagonal) + ((1-rho[:, t])*z[:, t]).unflatten(-1, (-1, 2))
                outputs.append(state.flatten(-2))
            expected = torch.stack(outputs, 1)
            torch.testing.assert_close(seq, expected, atol=1e-12, rtol=1e-12)
            args = (z, r, theta, initial)
            g1 = torch.autograd.grad(seq.square().sum()+end.square().sum(), args, retain_graph=True)
            g2 = torch.autograd.grad(expected.square().sum()+state.square().sum(), args)
            for a, b in zip(g1, g2):
                torch.testing.assert_close(a, b, atol=1e-10, rtol=1e-10)

    def test_native_zero_angle_and_partition(self):
        z = torch.randn(2, 191, 12, dtype=torch.double)
        rho = (.5+.49*torch.rand(2, 191, 6, dtype=torch.double)).repeat_interleave(2, -1)
        s = torch.randn(2, 12, dtype=torch.double)
        zero = torch.zeros(2, 191, 6, dtype=torch.double)
        a, b = parent.scan(z, rho, s)
        for diagonal in (False, True):
            c, d = paired_scan(z, rho, zero, s, diagonal)
            torch.testing.assert_close(a, c, atol=1e-12, rtol=1e-12)
            torch.testing.assert_close(b, d, atol=1e-12, rtol=1e-12)
            theta = torch.randn_like(zero)
            full, end = paired_scan(z, rho, theta, s, diagonal)
            parts=[]; carried=s
            for lo, hi in ((0, 1), (1, 67), (67, 191)):
                y, carried = paired_scan(z[:,lo:hi],rho[:,lo:hi],theta[:,lo:hi],carried,diagonal)
                parts.append(y)
            torch.testing.assert_close(torch.cat(parts,1),full,atol=1e-12,rtol=1e-12)
            torch.testing.assert_close(carried,end,atol=1e-12,rtol=1e-12)
            self.assertEqual(end.untyped_storage().nbytes(), end.numel()*end.element_size())

    def test_model_causality_restore_and_angle_learning(self):
        model = install(parent.Model(parent.Config(16,'HH',24,2)).double(),'rotation')
        for block in model.blocks:
            block.angle_gain.data.fill_(.2)
        x=torch.randint(0,256,(2,71))
        model.eval()
        full,state=model(x,carry=True)
        first,carry=model(x[:,:19],carry=True)
        buffer=io.BytesIO();torch.save(carry,buffer);buffer.seek(0)
        restored=torch.load(buffer,weights_only=True)
        tail,end=model(x[:,19:],state=restored,carry=True)
        torch.testing.assert_close(full,torch.cat((first,tail),1),atol=2e-6,rtol=2e-6)
        changed=x.clone();changed[:,19:]=torch.randint(0,256,changed[:,19:].shape)
        torch.testing.assert_close(full[:,:19],model(changed)[:,:19],atol=1e-10,rtol=1e-10)
        model.train();model(x).square().mean().backward()
        for block in model.blocks:
            self.assertTrue(torch.isfinite(block.angle_gain.grad).all())
            self.assertGreater(block.angle_gain.grad.abs().sum().item(),0)

    def test_full_17m_zero_angle(self):
        native=build().eval()
        control=install(copy.deepcopy(native),'zero').eval()
        self.assertEqual(parent.count(native),16996100)
        self.assertEqual(parent.count(control)-parent.count(native),2304)
        x=torch.randint(0,256,(1,9))
        with torch.no_grad():
            a,sa=native(x,carry=True);b,sb=control(x,carry=True)
        torch.testing.assert_close(a,b,atol=1e-6,rtol=1e-6)
        for left,right in zip(sa[0],sb[0]):
            for aa,bb in zip(left,right):
                if aa is not None:
                    self.assertEqual(aa.shape,bb.shape)
                    torch.testing.assert_close(aa,bb,atol=1e-6,rtol=1e-6)

    def test_long_horizon_stability(self):
        z=torch.randn(1,16384,8)
        rho=torch.full_like(z,.99)
        theta=torch.randn(1,16384,4)*math.pi
        for diagonal in (False,True):
            y,s=paired_scan(z,rho,theta,diagonal=diagonal)
            self.assertTrue(torch.isfinite(y).all())
            self.assertTrue(torch.isfinite(s).all())

if __name__ == '__main__':
    unittest.main(verbosity=2)
