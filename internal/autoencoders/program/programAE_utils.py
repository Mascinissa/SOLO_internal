import pickle
from tqdm.auto import tqdm
import numpy as np
import random
import torch
from torch import nn
from torch import optim
from torch.nn import functional as F
import math
import re
import math
import sympy
import json
from zipfile import ZipFile
from torch.cuda.amp import GradScaler

MAX_CHILDREN = 7 # durbin as a max of 6
PROG_ELEM_TYPES = ['loop','comp']


MAX_DEPTH = 5
MAX_BUFFER_DIM = 5
MAX_BUFFER_ID = 10

# "le" is only present in one benchmark "correlation" and not in the generated programs
# "eq" is only present in one benchmark "nussinov" and not in the generated programs
EXPR_TYPES = ['val','access','mul','sqrt','add','max','div','sub','min','cast','le','eq']
# bool is only present in "correlation" and "nussinov" and not in the generated programs
DATA_TYPES = ['int32','float32','float64', 'bool']


def load_annotations_from_zip(zip_path, program_names=None):
    """
    Load annotations from a ZIP archive.

    For each program folder:
      - Prefer <program>_annotations.json if present.
      - Otherwise fall back to <program>_explored_schedules.json and extract
        the 'program_annotation' field.

    Args:
        zip_path: Path to the ZIP file.
        program_names: Optional list of program folder names to load.

    Returns:
        A dict mapping program name -> parsed annotation content.
    """
    result = {}
    allowed = set(program_names) if program_names is not None else None

    with ZipFile(zip_path, "r") as zf:
        for name in tqdm(zf.namelist()):
            if name.endswith("/"):
                continue

            parts = name.split("/", 1)
            if len(parts) != 2:
                continue  # skip files not inside a top-level program folder

            program_name, filename = parts
            if allowed is not None and program_name not in allowed:
                continue

            if filename == f"{program_name}_annotations.json":
                with zf.open(name) as f:
                    result[program_name] = json.load(f)

            elif (
                filename == f"{program_name}_explored_schedules.json"
                and program_name not in result
            ):
                with zf.open(name) as f:
                    data = json.load(f)
                result[program_name] = data.get("program_annotation")

    return result

class LoopsDepthException(Exception):
    pass

class NanValException(Exception):
    pass

class MaxChildrenException(Exception):
    pass

class CompNotFoundException(Exception):
    pass



def get_program_preorder_traversal(program_annotations, comp_or_loop_name='program_root', depth=-1):
    """ Return a list the preorder traversal of the program. Each element in the list is a dict containing basic info about a loop or computation
    """
    if comp_or_loop_name=='program_root': # if this is the first call, the children are the roots
        iterators_dict = program_annotations['iterators']
        children_names = [iter for iter in iterators_dict if iterators_dict[iter]['parent_iterator'] == None]
        type_ = 'loop'
    elif comp_or_loop_name in program_annotations['iterators']:
        iter_dict = program_annotations['iterators'][comp_or_loop_name]
        children_names = iter_dict['child_iterators']+iter_dict['computations_list']
        type_ = 'loop'
    elif comp_or_loop_name in program_annotations['computations']:
        children_names = []
        type_ = 'comp'
    else:
        print("error:",comp_or_loop_name,"is not a computation name nor a loop name")
        return None
        
    pre_order_traversal = [{'name':comp_or_loop_name, 'type':type_, 'depth':depth, 'nb_children':len(children_names)}]
    # print(comp_or_loop_name,pre_order_traversal)

    children_names = sorted(children_names, key=lambda x:get_absolute_order(x,program_annotations))

    for child_name in children_names:
        pre_order_traversal+=get_program_preorder_traversal(program_annotations, child_name, depth+1)
    return pre_order_traversal

def get_absolute_order(comp_or_loop_name,program_annotations):
    """ Returns the absolute order of computation or loop w.r.t the preorder traversal of the program
    """
    if comp_or_loop_name in program_annotations['iterators']:
        iter_dict = program_annotations['iterators'][comp_or_loop_name]
        if 'absolute_order' in iter_dict: # if previously computed
            return iter_dict['absolute_order']
        # since we want to use the abs order for getting preorder traversal, we make sure the loop's order is smaller than all its children's. 
        # This is done by the -0.001. This works assuming that comp's abs order are always ints and a loop can't have >999 nested descendants 
        abs_order = min([get_absolute_order(child,program_annotations) for child in iter_dict['child_iterators']+iter_dict['computations_list']])-0.001
        iter_dict['absolute_order'] = abs_order # as an optimizatin to avoid recomputing during the recursion
        return iter_dict['absolute_order']
    elif comp_or_loop_name in program_annotations['computations']:
        return program_annotations['computations'][comp_or_loop_name]['absolute_order']
    else:
        print("error:",comp_or_loop_name,"is not a computation name nor a loop name")
        return None    
    
def get_parents_chain(program_annots, iterator_name):
    it = iterator_name
    chain = [it]
    while program_annots['iterators'][it]['parent_iterator']!=None:
        it = program_annots['iterators'][it]['parent_iterator']
        chain.append(it)
    return chain[::-1]

def get_loop_depth(program_annots, iterator_name):
    loop_depth=0
    it = iterator_name
    while program_annots['iterators'][it]['parent_iterator']!=None:
        it = program_annots['iterators'][it]['parent_iterator']
        loop_depth+=1
    return loop_depth
    
# A constraint matrix is the set of linear inequalities that describes the iteration domain.
# Example:
# if the iteration domain D is the follwoing
#     {i >= 0
#      i < 128
# D =  j >= 0
#      j < 32
#      k >= 0
#      k < 64}
# The iterator vector is 
# x = [i, 
#      j, 
#      k]
# The coeffcients matrix A would be:
#     [-1,   0,   0,
#       1,   0,   0,
# A=    0,  -1,   0,
#       0,   1,   0,
#       0,   0,  -1,
#       0,   0,   1]
# The second hand side of the equation b (constants vector) is the vector:
#     b= [0,
#         127,
#         0,
#         31,
#         0,
#         63]
# Since:
#    D = Ax<=b
# Get the two rows of the iteration matrix that relate to a given iterator_name    
def get_padded_initial_iteration_domain_rows(program_json, iterator_name, pad=True):
    #supports bounds of type ± i ± j ±...± cst and max(cst, iter)
    # comp_dict = program_json['computations'][comp_name] 
    # nb_dims = len(comp_dict['iterators'])

    loop_depth = get_loop_depth(program_json, iterator_name)
    if loop_depth+1>MAX_DEPTH: # Loops shouldn't go beyond MAX_DEPTH. +1 because loop_depths start from zero
        raise LoopsDepthException
    parents_chain = get_parents_chain(program_json, iterator_name)
    coeff_mat = np.zeros((2,loop_depth+1),int)
    constants_col = np.zeros((2),int)
    
    # for i,iterator_name_row in enumerate([iterator_name]):# rows loop
    iterator_name_row = iterator_name
        
    # set the diagonal-ish values
    coeff_mat[0,loop_depth]=-1
    coeff_mat[1,loop_depth]=1
    
    iterator_row_dict = program_json['iterators'][iterator_name_row]
    
    #get the simplified expression of the bounds
    upper_bound = str(sympy.simplify(iterator_row_dict['upper_bound'])).replace(' ','')
    lower_bound = str(sympy.simplify(iterator_row_dict['lower_bound'])).replace(' ','')
    
    # # in some special cases, the lower bound of i appears as max(cst, iter) when iter<=i. The following is a non-general solution
    # if 'max' in lower_bound or 'Max' in lower_bound:
    #     lower_bound = re.findall(r'[mM]ax\(.+,(.+)\)',lower_bound)[0]
    
    
    # find the iterator names and constants used in the bounds
    iterators_in_upper = re.findall(r'[a-zA-Z]\w*', upper_bound)
    iterators_in_upper = [x for x in iterators_in_upper if x.lower() not in ("min", "max")] #temp hack to remove min and max
    constants_in_upper = re.findall(r'(?:^|\+|-)\d+', upper_bound)
    iterators_in_lower = re.findall(r'[a-zA-Z]\w*', lower_bound)
    iterators_in_lower = [x for x in iterators_in_lower if x.lower() not in ("min", "max")] #temp hack to remove min and max
    constants_in_lower = re.findall(r'(?:^|\+|-)\d+', lower_bound)
    
    #if no constants used, set to 0
    if not constants_in_upper:
        constants_in_upper = [0]
    else:
        constants_in_upper = [sum(int(x) for x in constants_in_upper)] # non general fix for cases like Min(49,i3-2)+1
        # if not len(constants_in_upper)==1:
        #     print(upper_bound,'#upper##',constants_in_upper)
        #     print(program_json)
        # assert len(constants_in_upper)==1
   
    if not constants_in_lower:
        constants_in_lower = [0]
    else:
        if not len(constants_in_lower)==1:
            print(lower_bound,'#lower##',constants_in_lower)
        # assert len(constants_in_lower)==1
    
    #for each iterator in the bounds expression, set the corresponding values in the matrix
    for iter_name in iterators_in_upper:
        if not iter_name in parents_chain: # if the iterator has been renamed due to confilict, find the new name using the iter_name as a prefix
            matches = list(filter(lambda x: x.startswith(iter_name), parents_chain))
            if not len(matches)==1:
                print(parents_chain,iter_name,matches)
            assert len(matches)==1 # there has to be one match only, otherwise it means that multiple iterators have the same prefix
            iter_name = matches[0]
                
        col_idx = parents_chain.index(iter_name)
        if '-'+iter_name in upper_bound:
            coeff_mat[1,col_idx]=1
        else:
            coeff_mat[1,col_idx]=-1
    constants_col[1]= int(constants_in_upper[0])-1 #adding a -1 because we are representing a non-strict inequality
    
    for iter_name in iterators_in_lower:
        if not iter_name in parents_chain: # if the iterator has been renamed due to confilict, find the new name using the iter_name as a prefix
            matches = list(filter(lambda x: x.startswith(iter_name), parents_chain))
            assert len(matches)==1 # there has to be one match only, otherwise it means that multiple iterators have the same prefix
            iter_name = matches[0]
        col_idx = parents_chain.index(iter_name)
        if '-'+iter_name in lower_bound:
            coeff_mat[0,col_idx]=-1
        else:
            coeff_mat[0,col_idx]=+1
    constants_col[0]= -int(constants_in_lower[0])
                
#     constants_col = constants_col.reshape(-1,1)
    
    
    # Add padding if requested
    if pad:
        padded_coeff_mat = np.pad(coeff_mat, [(0,0),(0,MAX_DEPTH-(loop_depth+1))], mode='constant', constant_values=0)
        
#         #Edit: this idea has been dropped.!! For consistency, The padding of the coefficients part is done by adding -1,1 in a diagonal-ish manner
#         for i in range(nb_dims,MAX_DEPTH):
#             padded_coeff_mat[i*2,i]=-1
#             padded_coeff_mat[i*2+1,i]=1
            
        # padded_constants_col = np.pad(constants_col, [(0,MAX_DEPTH*2-nb_dims*2)], mode='constant', constant_values=0)
        padded_constants_col = constants_col
        return padded_coeff_mat, padded_constants_col
    else:
        return coeff_mat, constants_col
    
def get_a_child_comp(loop_name,program_annotations):
    """  
    Return a child computation of the given loop. This function does not care about the order of the returned computation
    This function is used to get iteration domain matrix which nesseciates a comp name as input
    """
    iterators_dict = program_annotations['iterators']
    it = loop_name
    while iterators_dict[it]['computations_list']==[]:
        it = iterators_dict[it]['child_iterators'][0]
    return iterators_dict[it]['computations_list'][0]

def get_computation_embedding(function_name, comp_name, embeddings_dict):
    # reads embeddings from a saved dict
    if function_name in embeddings_dict and comp_name in embeddings_dict[function_name]:
        return embeddings_dict[function_name][comp_name]
    else:
        print(function_name,comp_name, 'Not found in the pre-learned embeddings')
        raise CompNotFoundException
    
def symetric_log1p(x):
    sign = -1 if x<0 else 1
    return sign*math.log10(abs(x)+1)

def undo_symetric_log1p(x):
    sign = -1 if x<0 else 1
    return sign*(10**abs(x)-1)


def get_program_representation(program_annotations,function_name, embeddings_dict):
    """ Return a list of vector representing the input program in its preorder traversal
    """
    # function_name = program_annotations['function_name'] if 'function_name' in program_annotations else program_annotations['program_name']
    preorder_traversal = get_program_preorder_traversal(program_annotations)

    program_vectors_list = []
    
    for elem in preorder_traversal:

        if elem['type']=='loop':
            loop_name = elem['name']
            # one-hot encoding of whether it's a loop or comp
            elem_type_vect = [0]*len(PROG_ELEM_TYPES)
            elem_type_vect[PROG_ELEM_TYPES.index('loop')]=1
            

            # Loop depth as a one hot encoding.
            if elem['depth']+1>MAX_DEPTH: # Loops shouldn't go beyond MAX_DEPTH. we add+1 because depths start from 0
                raise LoopsDepthException
            elem_depth_vect = [0]*(MAX_DEPTH+1) # We use MAX_DEPTH+1 because computation's depth can exeed max depth by 1 (i.e a comps depth can be 5 (assuming outermost loop depth is 0) therefore we need a vect of len 6)
            if loop_name != 'program_root': # if it's not the program root. Otherwise we keep elem_depth_vect as zeroes because program_root's actual depth is -1
                elem_depth_vect[elem['depth']] = 1
                
            # number of children as a one-hot encoding 
            if elem['nb_children']>MAX_CHILDREN:
                raise MaxChildrenException
            elem_nb_children_vect = [0]*(MAX_CHILDREN+1)
            elem_nb_children_vect[elem['nb_children']] = 1
            
            #get the two rows of the iteration domain matrix that represent the bounds of this loop
            if loop_name != 'program_root':
                # child_comp = get_a_child_comp(loop_name,program_annotations)
                # assert elem['depth']==program_annotations['computations'][child_comp]['iterators'].index(loop_name) # just to make sure that the depth computed in the preorder is coherent with its depth according the child comp
                # # TODO This part can be easily optimized, instead of gettting the iter matrix of the whole nest, we can get the one corresponding to the loop directly
                # coeff_mat, constants_col = get_padded_initial_iteration_domain(program_annotations, child_comp, pad=True)
                # lower_bound_row = coeff_mat[elem['depth']*2,:].tolist()  
                # upper_bound_row = coeff_mat[elem['depth']*2+1,:].tolist()
                # adding the log10(1+x) from  the constants_col
                # lower_bound_row += [symetric_log1p(constants_col[elem['depth']*2])]
                # upper_bound_row += [symetric_log1p(constants_col[elem['depth']*2+1])]

                # optimized version of the above
                # print(function_name,loop_name)
                coeff_mat_rows, constants_col_rows = get_padded_initial_iteration_domain_rows(program_annotations, loop_name, pad=True)
                lower_bound_row = coeff_mat_rows[0,:].tolist()  
                upper_bound_row = coeff_mat_rows[1,:].tolist()
                # adding the log10(1+x) from  the constants_col
                lower_bound_row += [symetric_log1p(constants_col_rows[0])]
                upper_bound_row += [symetric_log1p(constants_col_rows[1])]
                
                iter_dom_vect = lower_bound_row + upper_bound_row
                
            else: # i.e. loop_name == 'program_root'
                # Consider the program root as a loop with one iteration
                lower_bound_row = [0]*(MAX_DEPTH+1)
                upper_bound_row = [0]*MAX_DEPTH + [symetric_log1p(1)] # upper bound of program root is considered 1
                iter_dom_vect = lower_bound_row + upper_bound_row

            # computation embedding place holder
            COMP_EMBED_SIZE = len(next(iter(next(iter(embeddings_dict.values())).values()))) if embeddings_dict else 60
            computation_embedding = [0]*COMP_EMBED_SIZE

            
            elem_vect = elem_type_vect + elem_depth_vect + elem_nb_children_vect + iter_dom_vect + computation_embedding
            
            

        elif elem['type']=='comp':
            comp_name = elem['name']
            # one-hot encoding of whether it's a loop or comp
            elem_type_vect = [0]*len(PROG_ELEM_TYPES)
            elem_type_vect[PROG_ELEM_TYPES.index('comp')]=1

            # Loop depth as a one hot encoding. We use MAX_DEPTH+1 because computation's depth can exeed max depth by 1
            elem_depth_vect = [0]*(MAX_DEPTH+1)
            elem_depth_vect[elem['depth']] = 1

            # place holder for number of children as a one-hot encoding 
            elem_nb_children_vect = [0]*(MAX_CHILDREN+1)

            # place holder for the iter_dom_vect
            iter_dom_vect = [0]*(MAX_DEPTH+1)*2

            # get the pre learned embedding of the computation
            computation_embedding = get_computation_embedding(function_name, comp_name, embeddings_dict)

            elem_vect = elem_type_vect + elem_depth_vect + elem_nb_children_vect + iter_dom_vect + computation_embedding
            
            

        else:
            print('Error, unrecognized element type', elem['type'])
            return
            
        program_vectors_list.append(elem_vect)
    return program_vectors_list

def get_programs_representation_list(programs_dict, embeddings_dict):
    programs_repr_dict = {}

    for function_name in tqdm(programs_dict):
        # print(function_name)
        program_json = programs_dict[function_name]
        program_annot = program_json['program_annotation'] if 'program_annotation' in program_json else program_json
        # if too many buffers, drop the program (because the representation will need to be much bigger)
        if len(program_annot['buffers']['buffers_info'].keys()) > MAX_BUFFER_ID:
            continue
        try:
            program_vectors = get_program_representation(program_annot, function_name, embeddings_dict)
        except LoopsDepthException:
            print('LoopsDepthException', function_name)
            continue
        except NanValException:
            print('NanValException', function_name)
            continue
        except MaxChildrenException:
            print('MaxChildrenException', function_name)
            continue
        except CompNotFoundException:
            print('CompNotFoundException', function_name)
            continue

                
        programs_repr_dict[function_name] = program_vectors

    return programs_repr_dict


class PositionalEncoding(nn.Module):
    def __init__(self, emb_size: int, dropout: float, maxlen: int = 5000):
        assert emb_size % 2 == 0
        super(PositionalEncoding, self).__init__()
        den = torch.exp(-torch.arange(0, emb_size, 2) * math.log(10000) / emb_size)
        pos = torch.arange(0, maxlen).reshape(maxlen, 1)
        pos_embedding = torch.zeros((maxlen, emb_size))
        pos_embedding[:, 0::2] = torch.sin(pos * den)
        pos_embedding[:, 1::2] = torch.cos(pos * den)
        # Shape (1, maxlen, emb_size) so it broadcasts with (B, S, F) inputs.
        pos_embedding = pos_embedding.unsqueeze(0)

        self.dropout = nn.Dropout(dropout)
        self.register_buffer('pos_embedding', pos_embedding)

    def forward(self, token_embedding: torch.Tensor):
        # token_embedding: (B, S, F); slice PE along the sequence dim (dim=1).
        return self.dropout(token_embedding + self.pos_embedding[:, :token_embedding.size(1), :])
    
class program_autoencoder_mean(nn.Module):
    def __init__(self, input_size, embed_size, num_heads, num_layers, device, num_enc_layers=None, num_dec_layers=None):
        super().__init__()
        if num_enc_layers is None:
            num_enc_layers = num_layers
        if num_dec_layers is None:
            num_dec_layers = num_layers
        self.inputLin = nn.Linear(input_size, embed_size)
        self.transformerEncoder = nn.TransformerEncoder(
            nn.TransformerEncoderLayer(
                embed_size, nhead=num_heads, dim_feedforward=4 * embed_size,
                batch_first=True, norm_first=True, activation='gelu', dropout=0.0,
            ),
            num_layers=num_enc_layers,
            norm=nn.LayerNorm(embed_size),
        )
        self.transformerDecoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(
                embed_size, nhead=num_heads, dim_feedforward=4 * embed_size,
                batch_first=True, norm_first=True, activation='gelu', dropout=0.0,
            ),
            num_layers=num_dec_layers,
            norm=nn.LayerNorm(embed_size),
        )
        self.outputLin = nn.Linear(embed_size, input_size)
        self.pe = PositionalEncoding(embed_size, 0, maxlen=85)
        self.decoder_query = torch.nn.Parameter(torch.randn(1, 1, embed_size) * 0.02)
        # Multi-vector per-position bottleneck: E -> 32 -> E. Latent carries
        # 32 scalars per non-padded position (budget: 32 * true_seq_len).
        self.bottleneck_dim = 32
        self.bottleneck_down = nn.Linear(embed_size, self.bottleneck_dim)
        self.bottleneck_norm = nn.LayerNorm(self.bottleneck_dim)
        self.bottleneck_up = nn.Linear(self.bottleneck_dim, embed_size)
        self.device = device
        self.to(device)

    def forward(self, input_seq, padding_mask):  # input shape (batch, seq_len, features)
        batch_size, seq_len, _ = input_seq.shape
        embedded_input = self.inputLin(input_seq)                    # (B, S, E)
        pe_embbeded_input = self.pe(embedded_input)                  # (B, S, E)

        encoded_seq = self.transformerEncoder(
            pe_embbeded_input,
            src_key_padding_mask=padding_mask
        )                                                            # (B, S, E)

        latent = self.bottleneck_norm(self.bottleneck_down(encoded_seq))  # (B, S, D)
        memory = self.bottleneck_up(latent)                               # (B, S, E)

        # Non-AR decoder: positional-query tgt. No ground-truth teacher forcing.
        query_base = self.decoder_query.expand(batch_size, seq_len, -1)
        tgt = self.pe(query_base)

        decoded_seq = self.transformerDecoder(
            tgt=tgt,
            memory=memory,
            tgt_key_padding_mask=padding_mask,
            memory_key_padding_mask=padding_mask,
        )
        output = self.outputLin(decoded_seq)
        return output

    def get_latent_seq(self, input_seq, padding_mask=None):
        """Return the bottleneck latent sequence (B, S, bottleneck_dim).

        This is the actual learned representation in the new architecture:
        encoder output compressed through the per-position bottleneck.
        """
        embedded_input = self.inputLin(input_seq)
        pe_embbeded_input = self.pe(embedded_input)
        encoded_seq = self.transformerEncoder(pe_embbeded_input, src_key_padding_mask=padding_mask)
        latent = self.bottleneck_norm(self.bottleneck_down(encoded_seq))  # (B, S, bottleneck_dim)
        return latent

    def get_mean_encoded_seq(self, input_seq):  # input_seq (1, seq_len, nb_features)
        embedded_input = self.inputLin(input_seq)
        pe_embbeded_input = self.pe(embedded_input)
        encoded_seq = self.transformerEncoder(pe_embbeded_input)
        mean_encoded_seq = torch.mean(encoded_seq, dim=1, keepdim=True)
        return mean_encoded_seq  # (1, 1, nb_features)

    def get_encoded_seq(self, input_seq):  # input_seq (1, seq_len, nb_features)
        embedded_input = self.inputLin(input_seq)
        pe_embbeded_input = self.pe(embedded_input)
        encoded_seq = self.transformerEncoder(pe_embbeded_input)
        return encoded_seq

    def predict_next(self, mean_encoded_seq, prev_tokens):
        # mean_encoded_seq (1, 1, nb_features), prev_tokens (1, prev_seq_len, nb_features)
        embedded_prev_tokens = self.inputLin(prev_tokens)
        pe_embedded_prev_tokens = self.pe(embedded_prev_tokens)
        embbed_start_tok = self.inputLin(self.start_token)
        decoded_seq = self.transformerDecoder(
            tgt=torch.cat([embbed_start_tok, pe_embedded_prev_tokens], dim=1),
            memory=mean_encoded_seq,
            tgt_mask=nn.Transformer.generate_square_subsequent_mask(
                embedded_prev_tokens.shape[1], device=self.device
            ),
            tgt_is_causal=True,
        )
        output = self.outputLin(decoded_seq)
        return output

def masked_MSE(inputs, targets, mask):
    reshaped_neg_mask = ~mask.unsqueeze(-1)
    loss = F.mse_loss(inputs, targets, reduction='none')
    loss = (loss * reshaped_neg_mask.float()).sum() # gives sum over unmasked elements
    non_zero_elements = reshaped_neg_mask.sum()
    mse_loss_val = loss / non_zero_elements
    return mse_loss_val

def non_masked_MSE(inputs, targets, mask):
    loss = F.mse_loss(inputs, targets, reduction='mean')
    return loss

def pos_acc(inputs, targets, mask=None, non_zero_only=False, atol=1e-02, rtol=0):
    # [FIX] Align data types! Cast inputs to match targets (usually float32)
    # This resolves the bfloat16 vs float mismatch caused by AMP.
    if inputs.dtype != targets.dtype:
        inputs = inputs.to(targets.dtype)

    # [FIX] Explicitly make the mask boolean to prevent float/bool multiplication warnings
    curr_mask = torch.full_like(targets, True, dtype=torch.bool)
    
    if mask is not None:
        reshaped_neg_mask = ~mask.unsqueeze(-1)
        # using bitwise & is generally safer/standard for boolean masks in PyTorch
        curr_mask = curr_mask & reshaped_neg_mask 
        
    if non_zero_only:
        curr_mask = curr_mask & (targets != 0)
        
    nb_pos = curr_mask.sum()
    nb_accurate = ((torch.isclose(inputs, targets, atol=atol, rtol=rtol)) & curr_mask).sum()
    
    return nb_accurate / nb_pos

def batch_programs_representations(programs_repr_list, program_names, batch_size, device):  # batches the expression sequences, pads them, and return batched padded tensors and padding masks
    batches = []
    origins_batches = []
    padding_masks = []
    
    zipped = list(zip(programs_repr_list, program_names))

    random.Random(42).shuffle(zipped)

    programs_repr_list, program_names = zip(*zipped)
            
    
    for i in tqdm(range(math.ceil(len(programs_repr_list)/batch_size))):
        # print(i)
        batched_origins = program_names[i*batch_size:(i+1)*batch_size]
        batch = programs_repr_list[i*batch_size:(i+1)*batch_size]
        batch = nn.utils.rnn.pad_sequence([torch.Tensor(seq) for seq in batch], padding_value=-1, batch_first=True)
        padding_mask = (batch == -1).all(dim=2)
        batches.append(batch.to(device))
        origins_batches.append(batched_origins)
        padding_masks.append(padding_mask.to(device))
    return batches, padding_masks, origins_batches


def train_model(model, criterion, optimizer, dataloader, experiment_dir, num_epochs=10, save_path="best_model.pt", logger=None, device='cuda:0', scheduler=None):
    
    # Initialize the GradScaler for AMP
    scaler = torch.amp.GradScaler('cuda')
    
    # Track best validation accuracy for checkpointing
    best_val_acc = 0.0

    for epoch in range(num_epochs):
        for phase in ['train', 'validation']:
            if phase == 'train':
                model.train()
            else:
                model.eval()

            running_loss = 0.0
            accuracies = []

            for inputs, masks in tqdm(dataloader[phase]):
                
                if phase == 'train':
                    # Faster gradient zeroing
                    optimizer.zero_grad(set_to_none=True)
                    
                    # Forward pass with Automatic Mixed Precision (bfloat16 for A100)
                    with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                        outputs = model(inputs, masks)
                        loss = criterion(outputs, inputs, masks)

                    # Backward pass and optimize with scaler
                    scaler.scale(loss).backward()
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    scaler.step(optimizer)
                    scaler.update()
                    if scheduler is not None:
                        scheduler.step()

                else:
                    # Validation phase: no grads, but still use AMP for speed
                    with torch.no_grad():
                        with torch.autocast(device_type='cuda', dtype=torch.bfloat16):
                            outputs = model(inputs, masks)
                            loss = criterion(outputs, inputs, masks)

                running_loss += loss.detach() 
                
                # Calculate accuracy but keep the tensor on the GPU (removed .cpu())
                acc = pos_acc(outputs, inputs, masks, non_zero_only=False).detach()
                accuracies.append(acc)

            # Compute the epoch averages in one fast operation on the GPU, then move to CPU
            epoch_loss = (running_loss / len(dataloader[phase])).item()
            
            # Replaced np.mean(accuracies) since the items are now GPU tensors
            epoch_acc = torch.stack(accuracies).mean().item()

            if phase == 'train':
                train_loss = epoch_loss
                train_acc = epoch_acc
            elif phase == 'validation':                
                msg = f"Epoch {epoch}/{num_epochs - 1} | Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | Val Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}"
                if logger:
                    logger.info(msg)
                else:
                    print(msg)
                    
                # --- CHECKPOINT SAVING LOGIC ---
                if epoch_acc > best_val_acc:
                    best_val_acc = epoch_acc
                    if logger:
                        logger.info(f"--> New best validation accuracy: {best_val_acc:.4f}. Saving model...")
                    else:
                        print(f"\n--> New best validation accuracy: {best_val_acc:.4f}. Saving model...")
                    
                    # Safely handle torch.compile state dict prefixes
                    if hasattr(model, '_orig_mod'):
                        state_dict = model._orig_mod.state_dict()
                    else:
                        state_dict = model.state_dict()
                        
                    torch.save(state_dict, save_path)


        # # Benchmark evaluation (one batch)
        # model.eval()
        # with torch.no_grad():
        #     with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        #         bench_outputs = model(bench_batches[0], bench_padding_masks[0])
        #         bench_acc = pos_acc(
        #                 model(bench_batches[0],bench_padding_masks[0]),
        #                 bench_batches[0],
        #                 bench_padding_masks[0],
        #                 non_zero_only=False,
        #                 atol = 1e-2,
        #         ).item()


        
