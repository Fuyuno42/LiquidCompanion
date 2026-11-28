"""Independent synthetic contexts; train the recurrent core and eight outputs end-to-end."""
from pathlib import Path
import torch
from liquidcompanion.networks import Network
from liquidcompanion.synthetic import dataset


def social_data(seed, n, length=16):
    x, dt, basic = dataset(seed, n, length)
    rng = torch.Generator().manual_seed(seed+30)
    contexts = torch.rand(n, 1, 6, generator=rng).expand(-1,length,-1).clone()
    contexts[:,:,0] = (x[:,:,1] + .2*contexts[:,:,0]).clamp(0,1)
    c = contexts
    target = basic.clone()
    target[:,:,4] = (.33*basic[:,:,4] + .30*c[:,:,1] + .33*c[:,:,4] +
                     .18*x[:,:,2] + .13*c[:,:,3] - .47*c[:,:,0] - .30*c[:,:,2] +
                     .08*(c[:,:,5]-.5)).clamp(.02,.98)
    target[:,:,3] = (.8*basic[:,:,3]+.12*c[:,:,4]+.08*c[:,:,5]).clamp(0,1)
    extra = torch.stack((.15+.7*x[:,:,2]+.1*(1-x[:,:,3]), c[:,:,3],
                         .20+.30*c[:,:,3]+.30*c[:,:,4]+.12*c[:,:,5]-.15*c[:,:,2]), -1)
    return torch.cat((x,c),-1), dt, torch.cat((target,extra.clamp(0,1)),-1)


def train(kind):
    torch.manual_seed(303)
    net = Network(kind,32,21,8)
    opt = torch.optim.Adam(net.parameters(),lr=.009)
    x,dt,y = social_data(303,512)
    for _ in range(240):
        ids=torch.randint(len(x),(18,))
        loss=(net.rollout(x[ids],dt[ids])-y[ids]).square().mean()
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        opt.step()
    torch.save(dict(format=2,kind=kind,hidden_size=32,input_size=21,outputs=8,
                    weights=net.state_dict()),Path(f"models/{kind}-social-v03.pt"))
    x,dt,y=social_data(904,64)
    with torch.no_grad():
        print(kind,"test MSE", (net.rollout(x,dt)-y).square().mean().item())


if __name__ == "__main__":
    torch.set_num_threads(1)
    for kind in ("ltc","gru"):
        train(kind)
