import argparse
from tqdm.auto import tqdm
from schedule_string_utils import *
from data_utils import *
import re

    

def get_program_preorder_traversal(program_annotations, comp_or_loop_name='program_root', depth=-1):
    """ Return a list the preorder traversal of the program. Each element in the list is a dict containing basic info about a loop or computation
    """
    if comp_or_loop_name=='program_root': # if this is the first call, the children are the roots
        iterators_dict = program_annotations['iterators']
        children_names = [iter for iter in iterators_dict if iterators_dict[iter]['parent_iterator'] == None]
        children_names = [iter for iter in children_names if not (iterators_dict[iter]['lower_bound']=='0' and iterators_dict[iter]['upper_bound']=='1')] # skip the dummy iterators (extent of 1)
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

def get_comp_name_mappings(program_annotations, mapping_type):
    """
    Returns the mapping dicts for the given mapping type
    """
    if mapping_type == 'comp_level':
        new_name_to_orig_name ={f'comp{i:02d}': comp_name for i, comp_name in enumerate(sorted(program_annotations['computations'].keys(), key=lambda x: get_absolute_order(x,program_annotations)))}
        orig_name_to_new_name = {v: k for k, v in new_name_to_orig_name.items()}
        return {"new_name_to_orig_name":new_name_to_orig_name, "orig_name_to_new_name":orig_name_to_new_name}
    elif mapping_type == 'block_level':
        # get the block name from the computation name
        preorder_traversal = get_program_preorder_traversal(program_annotations)
        block_name_to_comp_list = {}
        for elem in preorder_traversal[1:]:               
            if elem['type'] == 'loop':
                curr_comp_block_id = None
                if program_annotations['iterators'][elem['name']]['computations_list']: # if loop has comps, make a comp block ID
                    curr_comp_block_id = 'block'+str(len(block_name_to_comp_list)).zfill(2)
                    block_name_to_comp_list[curr_comp_block_id] = program_annotations['iterators'][elem['name']]['computations_list']
        comp_name_to_block_name = {comp_name: block_name for block_name, comp_list in block_name_to_comp_list.items() for comp_name in comp_list}
        return {"new_name_to_orig_name":block_name_to_comp_list, "orig_name_to_new_name":comp_name_to_block_name}
    elif mapping_type is None:
        identity_map = {comp_name: comp_name for comp_name in program_annotations['computations'].keys()}
        return {"new_name_to_orig_name":identity_map, "orig_name_to_new_name":identity_map}
    else:
        print("error:",mapping_type,"is not a valid mapping type")
        return None
    

def parse_args():
    parser = argparse.ArgumentParser(description="Extract top schedules.")
    
    parser.add_argument(
        '--sources', 
        type=str, 
        nargs='+',
        required=True, 
        help='A list of paths as strings (required) of .zip files in with jsons in RAW_DATA structure and looperset format'
    )
    
    parser.add_argument(
        '--prog_names', 
        nargs='+', 
        default=["all"], 
        help='Either "all" or a list of strings. default is "all"'
    )
    
    parser.add_argument(
        '--output_form', 
        type=str, 
        choices=["lm", "tiralib"], 
        default="lm", 
        help='The form of the output schedule strings. A string either "lm" or "tiralib". default is "lm"'
    )
    
    parser.add_argument(
        '--mapping_type', 
        type=str, 
        choices=["comp_level", "block_level"], 
        default=None, 
        help='A string either "comp_level", "block_level" or None. Default is None'
    )
    
    parser.add_argument(
        '--max_scheds', 
        type=int, 
        default=None, 
        help='int or None, default is None'
    )
    
    parser.add_argument(
        '--percent_threshold', 
        type=float, 
        default=0.1, 
        help='A float between 0 and 1. default 0.1'
    )
    
    parser.add_argument(
        '--include_slowdowns', 
        action='store_true', 
        help='bool. default is False. Include flag to set to True.'
    )
    
    parser.add_argument(
        '--output_path', 
        type=str, 
        required=True, 
        help='string required'
    )
    
    parser.add_argument(
        '--autoUnrollLevel', 
        action='store_true', 
        help='Set unroll loop level to L-1 in all schedules.'
    )
    
    parser.add_argument(
        '--autoSkewFactors', 
        action='store_true', 
        help='Set skew factors to 0,0 in all schedules.'
    )

    args = parser.parse_args()
    
    # Process prog_names to be either the string "all" or a list of strings
    if len(args.prog_names) == 1 and args.prog_names[0] == "all":
        args.prog_names = "all"
        
    return args

def main():
    args = parse_args()

    print('Loading jsons')
    jsons_dict = get_program_jsons_bulk(args.prog_names, sources = args.sources)

    per_program_top_targets_dict = dict()
    per_program_mapping_dict = dict()
    initial_execution_times_dict = dict()
    result_dict = {
        "top_schedules_per_program": per_program_top_targets_dict,
        "mapping_dict" : per_program_mapping_dict,
        "initial_execution_times": initial_execution_times_dict,
        "config": {
            "source": args.sources,
            "prog_names": args.prog_names,
            "output_form": args.output_form,
            "mapping_type": args.mapping_type,
            "max_scheds": args.max_scheds,
            "percent_threshold": args.percent_threshold,
            "include_slowdowns": args.include_slowdowns
        }
    }

    
    if args.mapping_type=="comp_level" or args.mapping_type=="block_level":
        select_mapping_dict = lambda prog_name: result_dict['mapping_dict'][prog_name]['orig_name_to_new_name']
    else:
        select_mapping_dict = lambda prog_name: None


    print('Extracting schedules')

    for prog_name,prog_json in tqdm(jsons_dict.items()):
        per_program_mapping_dict[prog_name] = get_comp_name_mappings(prog_json['program_annotation'], args.mapping_type)
        per_program_top_targets_dict[prog_name] = []
        init_exec = prog_json['initial_execution_time']
        initial_execution_times_dict[prog_name] = init_exec
        sorted_scheds = sorted(prog_json['schedules_list'], key=lambda x:min(x['execution_times']) if x['execution_times'] else float('inf'))
        top_exec = min(sorted_scheds[0]['execution_times'])
        top_sp = init_exec/top_exec
        sp_threshold = top_sp*(1-args.percent_threshold)
        for i,sched in enumerate(sorted_scheds):
            curr_exec = min(sched['execution_times']) if sched['execution_times'] else float('inf')
            sp = init_exec/curr_exec
            if sp<sp_threshold:
                break
            if sp<1 and not args.include_slowdowns:
                break
            if args.max_scheds is not None and i>=args.max_scheds:
                break
            schedule_str = sched['schedule_str'] if 'schedule_str' in sched else sched['tiralib_schedule_str'] if 'tiralib_schedule_str' in sched else sched['reconstructed_tiralib_schedule_str']
            if args.output_form == 'lm':
                lm_str = tiralib_sched_str_to_lm_sched_str(schedule_str, select_mapping_dict(prog_name))
                if args.autoUnrollLevel:
                    lm_str = re.sub(r"Unroll\([Ll]-?\d+,(\d+)\)", r"Unroll(L-1,\1)", lm_str)
                if args.autoSkewFactors:
                    lm_str = re.sub(r"Skew\(([Ll]-?\d+),([Ll]-?\d+),-?\d+,-?\d+\)", r"Skew(\1,\2,0,0)", lm_str)
                per_program_top_targets_dict[prog_name].append((lm_str,curr_exec))
            else:
                if args.autoUnrollLevel:
                    schedule_str = re.sub(r"U\([Ll]-?\d+,(\d+),comps=", r"U(L-1,\1,comps=", schedule_str)
                if args.autoSkewFactors:
                    schedule_str = re.sub(r"S\(([Ll]-?\d+),([Ll]-?\d+),-?\d+,-?\d+,comps=", r"S(\1,\2,0,0,comps=", schedule_str)
                per_program_top_targets_dict[prog_name].append((schedule_str,curr_exec))
                

    
    
    with open(args.output_path, 'w') as f:
        json.dump(result_dict, f)
    print("Saved in ",args.output_path)



if __name__ == "__main__":
    main()
