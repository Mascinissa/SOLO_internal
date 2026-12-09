import math
import re
import numpy as np
from tqdm.auto import tqdm

MAX_DEPTH = 5
MAX_BUFFER_DIM = 5
MAX_BUFFER_ID = 10

# "le" is only present in one benchmark "correlation" and not in the generated programs
# "eq" is only present in one benchmark "nussinov" and not in the generated programs
EXPR_TYPES = ['val','access','mul','sqrt','add','max','div','sub','min','cast','le','eq']
# bool is only present in "correlation" and "nussinov" and not in the generated programs
DATA_TYPES = ['int32','float32','float64', 'bool']

class LoopsDepthException(Exception):
    pass

class NanValException(Exception):
    pass

class UnsupportedExprException(Exception):
    pass

class MaxBufferIdException(Exception):
    pass

def get_padded_access_matrix(access_matrix, top_left_padding = False, add_frame = True):
    access_matrix = np.array(access_matrix)
    if access_matrix.shape[1]>(MAX_DEPTH + 1):
        raise LoopsDepthException
    if add_frame:
        access_matrix = np.c_[np.ones(access_matrix.shape[0]), access_matrix]  # adding tags for marking the used rows
        access_matrix = np.r_[[np.ones(access_matrix.shape[1])], access_matrix]  # adding tags for marking the used columns
    padded_access_matrix = np.zeros((MAX_BUFFER_DIM + int(add_frame), MAX_DEPTH + 1 + int(add_frame)))
    if top_left_padding:
        padded_access_matrix[-access_matrix.shape[0]:, -access_matrix.shape[1]:] = access_matrix  # adding padding to the access matrix from the top lef corner
    else:  # pad from the bottom right
        padded_access_matrix[:access_matrix.shape[0], :access_matrix.shape[1]-1] = access_matrix[:, :-1]  # adding padding to the access matrix before the last column
        padded_access_matrix[:access_matrix.shape[0], -1] = access_matrix[:, -1]  # appending the last columns
    return padded_access_matrix

def get_preorder_expression(e): # Retrun the expression in preorder as a list of expr dicts
    expression = [e]
    for c in e['children']:
        expression.extend(get_preorder_expression(c))
    return expression

def parse_isl_map(isl_map: str):
    # Extract the computation and buffer parts
    match = re.match(r'.*{\s*(\w+)\[([^\]]+)\]\s*->\s*(\w+)\[([^\]]+)\]\s*}', isl_map)
    if not match:
        raise ValueError("Invalid ISL map format")
    
    computation_name = match.group(1)
    comp_iterators = match.group(2).split(',')
    buffer_name = match.group(3)
    buffer_accesses = match.group(4).split(',')
    
    # Strip any spaces around iterators or accesses
    comp_iterators = [it.strip() for it in comp_iterators]
    buffer_accesses = [access.strip() for access in buffer_accesses]
    
    return comp_iterators, buffer_accesses

def extract_affine_coefficients(access, comp_iterators):
    """ 
    Extract coefficients of iterators in the affine expression.
    Example: access = 'i1 + 2*j2', comp_iterators = ['i1', 'j2', 'k']
    Output: [1, 2, 0, 0] (coefficients for i1, j2, k, and scalar term)
    """
    # Initialize coefficients (including one for the scalar term)
    coefficients = [0] * (len(comp_iterators) + 1)
    
    # Match terms like '2*i1' or 'i1' or '-i1', and extract the coefficients
    for i, it in enumerate(comp_iterators):
        # Modify the pattern to match iterator names with numbers or underscores
        term_pattern = re.compile(r'([+-]?\d*)\s*\*?\s*(' + re.escape(it) + r')(\b|$)')
        match = term_pattern.search(access)
        if match:
            coeff = match.group(1)
            coefficients[i] = int(coeff) if coeff and coeff != '+' and coeff != '-' else 1 if coeff == '' or coeff == '+' else -1
    
    # Handle the scalar part, which is just a constant not attached to any iterator
    scalar_pattern = re.compile(r'([+-]?\b\d+\b)(?![\*\w])')  # Match isolated constants (scalars) not tied to iterators
    scalar_match = scalar_pattern.search(access)
    
    if scalar_match:
        coefficients[-1] = int(scalar_match.group(1))
    
    return coefficients

def isl_map_to_write_access_matrix(isl_map: str):
    # Parse the ISL map
    comp_iterators, buffer_accesses = parse_isl_map(isl_map)
    
    # Initialize the access matrix (rows = buffer dimensions, columns = iterators + scalar)
    access_matrix = []
    
    # Process each buffer access and extract affine coefficients
    for access in buffer_accesses:
        row = extract_affine_coefficients(access, comp_iterators)
        access_matrix.append(row)
    
    return np.array(access_matrix).tolist()



def get_computation_representation(program_annot, comp_name):
    
    computation_dict = program_annot['computations'][comp_name]

    if len(computation_dict['iterators'])>MAX_DEPTH:
        raise LoopsDepthException

    expr_root = computation_dict['simplified_expression_representation'] if 'simplified_expression_representation' in computation_dict else computation_dict['expression_representation']
    buffers_info = program_annot['buffers']['buffers_info']
    # if buf_id:bu_name mapping exist in the program annotation, get it, otherwise build it
    buf_id_name_map = program_annot['buf_id_name_map'] if 'buf_id_name_map' in program_annot else {str(v['buffer_id']):buf_name for (buf_name,v) in buffers_info.items()}
    # get the preorder traversal of the expr as a list 
    preorder_expr_list = get_preorder_expression(expr_root)

    # add the write access to the expr list to be treated with the rest of the expression
    write_buffer_name = buf_id_name_map[str(computation_dict['write_buffer_id'])]
    write_access = {
        'expr_type': 'access',
        'dtype': buffers_info[write_buffer_name]['dtype'],
        'access_matrix': isl_map_to_write_access_matrix(computation_dict['write_access_relation']),
        'buffer_id': str(computation_dict['write_buffer_id']),
        'str': 'write_access[?]',
        'halide_str': 'write_access[?]',
        'children': []
    }

    expression_vectors_list = []
    # iterate over the exprs including the write access as first expr
    for expr in [write_access]+preorder_expr_list:
        if expr['expr_type'][-4:] in ['_f64','_f32']: # in the simplified halide expression, some operators have their dtype appened to their name
            expr['expr_type'] = expr['expr_type'][:-4]
        # one hot encoding of the expression type
        expr_type_vect = [0]*len(EXPR_TYPES)
        if expr['expr_type'] not in EXPR_TYPES:
            raise UnsupportedExprException
        expr_type_vect[EXPR_TYPES.index(expr['expr_type'])] = 1

        # some values simplify to nan. These should be dropped from the dataset
        if expr['expr_type']=='val' and math.isnan(float(expr['str'])):
            raise NanValException

        # If it is a value, store the log of the value. Not sure if it is useful.
        # We do sign(x)*log(|x|+1) so that when there is no value, ie x=0, log(x+1)=0, and the sing of the val is preserved
        # would log2 be better? since multiplying/adding by powers of two has special operation (eg shifting for multiplication)
        val_sign = -1 if (expr['expr_type']=='val' and float(expr['str'])<0) else 1
        val_vect = [val_sign*math.log10(abs(float(expr['str']))+1) if expr['expr_type']=='val' else 0]

        # The loop depth at which the expression is occuring. This should be useful at implying the access matrix nb cols
        loop_depth_vect = [math.log10(len(computation_dict['iterators']))]

        # One hot encoding of the data type
        dtype_vect = [0]*len(DATA_TYPES)
        dtype_vect[DATA_TYPES.index(expr['dtype'])] = 1
        
        # Preparing placeholder for access representation
        buf_id_vector = [0]*(MAX_BUFFER_ID+1)
        buf_dims_vector = [0]*(MAX_BUFFER_DIM)
        if expr['expr_type']!='access':
            # An empty access matrix if the expr is not an access. The size is computed assuming that frame not added
            access_matrix_vect = [0]*(MAX_BUFFER_DIM)*(MAX_DEPTH + 1)
            # A more general form would be access_matrix_vect = [0]*(MAX_BUFFER_DIM + int(add_frame))*(MAX_DEPTH + 1 + int(add_frame))
            
        else: # if the expr is an access fill out the placeholders.
            # one hot encoding of the buffer id
            # TODO if buf_id>MAX_BUFFER_ID raise exception and skip the program. Or better, at the prog repr gen, check the len of the buffer_info dict.
            if int(expr['buffer_id'])>MAX_BUFFER_ID:
                raise MaxBufferIdException
            buf_id_vector[int(expr['buffer_id'])] = 1

            # encoding the sizes of each of the dims of the buffer
            # use log(1+x) to differentiate between zero paddings and extent of 1
            buf_info = buffers_info[buf_id_name_map[expr['buffer_id']]]
            nb_buf_dims = len(buf_info['buffer_dimensions'])
            buf_dims_vector[:nb_buf_dims] = [math.log10(x+1) for x in buf_info['buffer_dimensions']]

            # The access matrix padded and flattened 
            access_matrix_vect = get_padded_access_matrix(expr['access_matrix'], top_left_padding=True, add_frame=False).flatten().tolist()

        expression_vectors_list.append(expr_type_vect + val_vect + loop_depth_vect + dtype_vect + buf_id_vector + buf_dims_vector + access_matrix_vect)

    return expression_vectors_list


def get_expressions_list(programs_dict):
    expressions_dict = {}
    for function_name in tqdm(programs_dict):
        # print(function_name)
        program_json = programs_dict[function_name]
        program_annot = program_json['program_annotation'] if 'program_annotation' in program_json else program_json
        # if too many buffers, drop the program (because the representation will need to be much bigger)
        if len(program_annot['buffers']['buffers_info'].keys()) > MAX_BUFFER_ID:
            continue
        for comp_name in program_annot['computations']:
            try:
                expression_vectors = get_computation_representation(program_annot, comp_name)
            except LoopsDepthException:
                print('LoopsDepthException', function_name, comp_name)
                continue
            except NanValException:
                print('NanValException', function_name, comp_name)
                continue
            except UnsupportedExprException:
                print('UnsupportedExprException', function_name, comp_name)
                continue
            expressions_dict[(function_name, comp_name)] = expression_vectors
    return expressions_dict



# Takes as input the prediction of the model (predicted expression vectors as list of lists) and rounds up the predicted features to enable expression reconstruction
def round_model_predicted_expr(pred_seq):
    rounded_pred_seq = []
    for pred_vector in pred_seq:

        #check if padding token. Just comparing the first few elements
        if (np.round(pred_vector[:len(EXPR_TYPES)]) == [-1]*len(EXPR_TYPES)).all():
            break

        rounded_vector = [0]*len(pred_vector)

        #argmax for the expr type
        curr_parse_idx = 0
        rounded_vector[curr_parse_idx + np.argmax(pred_vector[curr_parse_idx:len(EXPR_TYPES)])] = 1

        #predicted value. Keep it as it is
        curr_parse_idx = len(EXPR_TYPES)
        rounded_vector[curr_parse_idx] = pred_vector[curr_parse_idx]

        #Loop depth. round it to the closest int and put it back as log
        curr_parse_idx = curr_parse_idx+1
        loop_depth = round(10**pred_vector[curr_parse_idx])
        rounded_vector[curr_parse_idx] = math.log10(loop_depth)

        #Get dtype with argmax
        curr_parse_idx = curr_parse_idx+1
        rounded_vector[curr_parse_idx + np.argmax(pred_vector[curr_parse_idx:curr_parse_idx+len(DATA_TYPES)])] = 1

        #Buffer ID with argmax
        curr_parse_idx = curr_parse_idx+len(DATA_TYPES)
        rounded_vector[curr_parse_idx + np.argmax(pred_vector[curr_parse_idx:curr_parse_idx+MAX_BUFFER_ID+1])] = 1

        #Buffer dims. Round them to the closest int and put back as log(x+1)
        curr_parse_idx = curr_parse_idx + MAX_BUFFER_ID + 1
        buffer_dims_vect = [round(10**x-1) for x in pred_vector[curr_parse_idx:curr_parse_idx+MAX_BUFFER_DIM]]
        rounded_vector[curr_parse_idx:curr_parse_idx+MAX_BUFFER_DIM] =  [math.log10(1+x) for x in buffer_dims_vect]

        # Access matrix. Just round the rest of the vector
        curr_parse_idx = curr_parse_idx + MAX_BUFFER_DIM
        rounded_vector[curr_parse_idx:] = np.round(pred_vector[curr_parse_idx:]).astype(int).tolist()

        rounded_pred_seq.append(rounded_vector)

    return rounded_pred_seq

        
# retruns a list/string? of the the preorder expression based on its vector representation
def reconstruct_expression_from_representation(expression_vectors_list, strict_semantics=True):
    reconstructed_expr_dicts_list = []
    for expression_vector in expression_vectors_list:
        # print(expression_vector)
        curr_parse_idx = 0
        expr_type = EXPR_TYPES[expression_vector[:len(EXPR_TYPES)].index(1)]
        
        curr_parse_idx = len(EXPR_TYPES)
        val = 10**expression_vector[curr_parse_idx:curr_parse_idx+1][0]-1
    
        curr_parse_idx = curr_parse_idx+1
        loop_depth = int(10**expression_vector[curr_parse_idx:curr_parse_idx+1][0])
    
        curr_parse_idx = curr_parse_idx+1
        dtype = DATA_TYPES[expression_vector[curr_parse_idx:curr_parse_idx+len(DATA_TYPES)].index(1)]

        if strict_semantics : 
            if expr_type == 'access':
                curr_parse_idx = curr_parse_idx+len(DATA_TYPES)
                buffer_id = str(expression_vector[curr_parse_idx:curr_parse_idx+MAX_BUFFER_ID+1].index(1))
            
                curr_parse_idx = curr_parse_idx + MAX_BUFFER_ID + 1
                buffer_dims_vect = [round(10**x-1) for x in expression_vector[curr_parse_idx:curr_parse_idx+MAX_BUFFER_DIM]]
        
                # assumes that no frame is used
                curr_parse_idx = curr_parse_idx + MAX_BUFFER_DIM
                access_matrix_padded = np.array(expression_vector[curr_parse_idx:]).reshape(MAX_BUFFER_DIM,MAX_DEPTH+1).tolist()
        
                # assumes upper left padding
                buffer_dim = sum(x!=0 for x in buffer_dims_vect)
                access_matrix_unpadded = np.array(access_matrix_padded)[-buffer_dim:,-(loop_depth+1):].tolist()
            else:
                buffer_id = None
                buffer_dims_vect = None
                access_matrix_padded = None
                access_matrix_unpadded = None
        else:
            print('not implemented')
            pass # TODO when reconstructing from the model, allow the reconstructin of the other fields if the expr type is predicted wrong

        # get an str repr for vals and accesses
        if expr_type=='val':
            reconstructed_str = str(round(val,3)) if round(val,3)!=0 else str(val)
        elif expr_type=='access':
            dim_accesses = []
            for row in access_matrix_unpadded:
                dim_acc = ''
                for col,e in enumerate(row):
                    if e!=0:
                        if col!=len(row)-1:
                            dim_acc += (str(e)+'*' if e!=1 else '') + 'L' + str(col)
                        else:
                            dim_acc += ('+' if e>0 else '') + str(int(e))

                dim_accesses.append(dim_acc if dim_acc!='' else '0')
            reconstructed_str = 'buf_' + buffer_id + '(' + ','.join(dim_accesses) + ')'
        else:
            reconstructed_str=''
        

        reconstructed_expr_dict = {
            'expr_type' : expr_type,
            'val' : val,
            'loop_depth' : loop_depth,
            'dtype' : dtype,
            'buffer_id' : buffer_id,
            'buffer_dims_vect' : buffer_dims_vect,
            'access_matrix_padded' : access_matrix_padded,
            'access_matrix_unpadded' : access_matrix_unpadded,
            'str':reconstructed_str
        }
        reconstructed_expr_dicts_list.append(reconstructed_expr_dict)

    return reconstructed_expr_dicts_list
    
def get_expression_str_from_preorder_dict_list(reconstructed_expr_dicts_list):
    return ' '.join([rec_expr['str'] if (rec_expr['expr_type']=='val' or rec_expr['expr_type']=='access') else rec_expr['expr_type'] for rec_expr in reconstructed_expr_dicts_list])

def get_computations_str_from_preorder_dict_list(reconstructed_expr_dicts_list):
    # the first vector has to represent the write access
    write_acc_expr = reconstructed_expr_dicts_list[0]
    assert  write_acc_expr['expr_type']=='access'
    return write_acc_expr['str'] + ' = ' +' '.join([rec_expr['str'] if (rec_expr['expr_type']=='val' or rec_expr['expr_type']=='access') else rec_expr['expr_type'] for rec_expr in reconstructed_expr_dicts_list[1:]])

def get_buf_dims_depth_str_from_preorder_dict_list(reconstructed_expr_dicts_list):
    s = 'Expression length:' + str(len(reconstructed_expr_dicts_list)) + '\n'
    for expr in reconstructed_expr_dicts_list:
        if expr['buffer_id']!=None:
            s+= 'buf_'+str(expr['buffer_id'])+':'+'['+','.join([str(i) for i in expr['buffer_dims_vect']])+']: '+expr['dtype'] + '\n'
        if expr['expr_type']=='val':
            s+= str(expr['val']) + ': '+expr['dtype'] +'\n'
    s+='Loop depth:'+str(expr['loop_depth'])
    return s

  