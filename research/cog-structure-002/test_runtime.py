import os
import copy
import io
import unittest
import torch
import runtime as rt

torch.set_num_threads(2)
torch.set_default_device(os.environ.get("COG_TEST_DEVICE", "cpu"))
if torch.cuda.is_available():
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False

class RuntimeTests(unittest.TestCase):
    def setUp(self): torch.manual_seed(173)

    def test_forward_backward_serial(self):
        for diagonal in (False,True):
            for length in (1,3,63,64,65,129,1025):
                a=(torch.randn(2,length,3,2,dtype=torch.double)*.3).requires_grad_()
                c=torch.randn_like(a,requires_grad=True)
                s=torch.randn(2,3,2,dtype=torch.double,requires_grad=True)
                y=rt.scan_affine(a,c,s,diagonal)
                expected=[]; state=s
                for t in range(length):
                    state=rt.mul(a[:,t],state,diagonal)+c[:,t];expected.append(state)
                expected=torch.stack(expected,1)
                torch.testing.assert_close(y,expected,atol=1e-12,rtol=1e-12)
                weights=torch.randn_like(y)
                first=torch.autograd.grad((y*weights).sum()+y[:,-1].square().sum(),(a,c,s),retain_graph=True)
                second=torch.autograd.grad((expected*weights).sum()+expected[:,-1].square().sum(),(a,c,s))
                for x,z in zip(first,second):torch.testing.assert_close(x,z,atol=1e-11,rtol=1e-11)

    def test_gradcheck(self):
        for diagonal in (False,True):
            a=(torch.randn(1,3,1,2,dtype=torch.double)*.2).requires_grad_()
            c=torch.randn_like(a,requires_grad=True)
            s=torch.randn(1,1,2,dtype=torch.double,requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(lambda a,c,s:rt.scan_affine(a,c,s,diagonal),(a,c,s)))

    def test_partitions_and_zero_angle(self):
        z=torch.randn(2,193,8,dtype=torch.double)
        rho=(.5+.49*torch.rand(2,193,4,dtype=torch.double)).repeat_interleave(2,-1)
        theta=torch.randn(2,193,4,dtype=torch.double)
        state=torch.randn(2,8,dtype=torch.double)
        for diagonal in (False,True):
            full,end=rt.paired_scan(z,rho,theta,state,diagonal)
            parts=[]; s=state
            for lo,hi in ((0,1),(1,69),(69,130),(130,193)):
                y,s=rt.paired_scan(z[:,lo:hi],rho[:,lo:hi],theta[:,lo:hi],s,diagonal);parts.append(y)
            torch.testing.assert_close(full,torch.cat(parts,1),atol=1e-12,rtol=1e-12)
            torch.testing.assert_close(end,s,atol=1e-12,rtol=1e-12)
        native,ns=rt.scalar_scan(z,rho,state)
        zero,zs=rt.paired_scan(z,rho,torch.zeros_like(theta),state)
        torch.testing.assert_close(native,zero,atol=1e-12,rtol=1e-12)
        self.assertEqual(zs.untyped_storage().nbytes(),zs.numel()*zs.element_size())

    def test_model_gradients_optimizer_restore_causality(self):
        for mode in ('native','rotation','anisotropic'):
            model=rt.ref.parent.Model(rt.ref.parent.Config(16,'HH',24,2)).double()
            if mode!='native':
                rt.ref.install(model,mode)
                for block in model.blocks:block.angle_gain.data.fill_(.2)
            fast=rt.optimize(copy.deepcopy(model),mode)
            x=torch.randint(0,256,(2,71))
            a=model(x);b=fast(x)
            torch.testing.assert_close(a,b,atol=1e-7,rtol=1e-7)
            a.square().mean().backward();b.square().mean().backward()
            for (n,p),(m,q) in zip(model.named_parameters(),fast.named_parameters()):
                self.assertEqual(n,m)
                if p.grad is not None:torch.testing.assert_close(p.grad,q.grad,atol=2e-6,rtol=2e-5,msg=n)
            for mm in (model,fast):torch.optim.SGD(mm.parameters(),lr=.01).step()
            for p,q in zip(model.parameters(),fast.parameters()):torch.testing.assert_close(p,q,atol=1e-7,rtol=1e-7)
            fast.eval();full=fast(x)
            first,state=fast(x[:,:23],carry=True)
            buffer=io.BytesIO();torch.save(state,buffer);buffer.seek(0)
            tail=fast(x[:,23:],torch.load(buffer,weights_only=True))
            torch.testing.assert_close(full,torch.cat((first,tail),1),atol=3e-6,rtol=3e-6)
            changed=x.clone();changed[:,23:]=0
            torch.testing.assert_close(full[:,:23],fast(changed)[:,:23],atol=1e-10,rtol=1e-10)

    def test_17m_forward(self):
        for mode in ('native','rotation'):
            model=rt.build(mode,optimized=False).eval()
            if mode=='rotation':
                for block in model.blocks:block.angle_gain.data.fill_(.2)
            x=torch.randint(0,256,(1,65))
            with torch.no_grad():
                y=model(x)
                rt.optimize(model,mode)
                torch.testing.assert_close(y,model(x),atol=3e-6,rtol=3e-6)

    def test_low_precision_and_long_horizon(self):
        for dtype in (torch.float32,torch.bfloat16,torch.float16):
            z=torch.randn(1,16385,8).to(dtype).requires_grad_()
            rho=torch.full_like(z,.99,requires_grad=True)
            theta=torch.randn(1,16385,4).to(dtype).requires_grad_()
            y,s=rt.paired_scan(z,rho,theta)
            self.assertTrue(torch.isfinite(y).all())
            self.assertEqual(s.dtype,torch.float32)
            y.float().square().mean().backward()
            for p in (z,rho,theta):self.assertTrue(torch.isfinite(p.grad).all())
            ref,_=rt.ref.paired_scan(z.float(),rho.float(),theta.float())
            torch.testing.assert_close(y.float(),ref,atol=.004,rtol=.008)

if __name__=='__main__':unittest.main(verbosity=2)
