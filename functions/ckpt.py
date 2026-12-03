# Checkpoints of the slow simulations: each result is saved as soon as it is computed, so that a run that is interrupted can be restarted and skips what is done
import os
import pickle
def cached(name,fn): # result of fn(), computed once and saved under the name
        os.makedirs('./files/ckpt',exist_ok=True)
        path = './files/ckpt/'+name+'.pkl' # file of this result
        if os.path.exists(path): # already computed
                with open(path,'rb') as f: return pickle.load(f) # load it
        res = fn() # compute it
        with open(path+'.tmp','wb') as f: pickle.dump(res,f) # save it (in a temporary file first)
        os.replace(path+'.tmp',path) # and rename it, so that a partial file is never read
        return res
