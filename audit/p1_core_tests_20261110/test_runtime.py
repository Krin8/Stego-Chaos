from common import *
import io
record_command();verify_protocol()
with labels_closed():
 config(314);m=Head();opt=torch.optim.Adam(m.parameters(),lr=.0005);rng=np.random.default_rng(314);x=torch.randn(2,768,3,3)
 def step():
  m.train();opt.zero_grad(set_to_none=True);_,z=m(x);loss=z.square().mean();loss.backward();opt.step();return float(loss.detach())
 step();buf=io.BytesIO();torch.save(capture(m,opt,rng,np.arange(2),0,1,0),buf)
 wantloss=step();want={k:v.clone() for k,v in m.state_dict().items()};buf.seek(0);saved=torch.load(buf,weights_only=True)
 restore(saved,m,opt,rng);gotloss=step();mx=max(float((m.state_dict()[k]-v).abs().max()) for k,v in want.items())
 assert wantloss==gotloss and mx==0
 visited=[];bad=0
 for j,healthy in enumerate([False,False,False,True]):
  bad=bad_next(bad,healthy);visited.append(j)
  if bad>=3:break
 assert visited==[0,1,2]
 # Independent dense versus packed-count and nearest224 reference checks.
 a=np.random.default_rng(7).random((3,512,512))>.7;y=np.random.default_rng(8).random((512,512))>.8
 packed=np.packbits(a,axis=-1);tr=np.packbits(y,axis=-1);tp=np.bitwise_count(packed&tr).sum((-2,-1));assert np.array_equal(tp,(a&y).sum((-2,-1)))
 ix=np.arange(224)*512//224;unpacked=np.unpackbits(packed[:,ix,:],axis=-1)[:,:,ix]
 ref=torch.nn.functional.interpolate(torch.from_numpy(a.astype(np.float32))[:,None],size=(224,224),mode='nearest')[:,0].numpy()
 assert np.array_equal(unpacked,ref)
 write_json(HERE/'RUNTIME_TESTS.json',dict(adam_state_nonempty=True,next_update_loss_identical=True,next_update_parameter_max_difference=mx,collapse_stops_before_fourth_check=True,packed_scoring_matches_dense=True,nearest224_matches_project_backend=True,synthetic_only=True,labels_opened=0))
 print('RUNTIME_TESTS_PASS',flush=True)
