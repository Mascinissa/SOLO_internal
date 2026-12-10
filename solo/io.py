"""File helpers: read a program's annotations / generator source / PolyBench init sidecar from the source zips
(data.raw_data_zip_files), and load / dump JSON and pickle.
"""
import zipfile
import json
from tqdm.auto import tqdm
from solo.schedules import *
import random
import re
import gzip
from pathlib import Path
import pickle

    
def get_program_json(target_program, sources):
    for source in sources:
        try:
            with zipfile.ZipFile(source, 'r') as zf:
                with zf.open(f"{target_program}/{target_program}_explored_schedules.json") as f:
                    return json.load(f)
        except KeyError:
            continue
        except FileNotFoundError:
            continue

    print(f"{target_program}_explored_schedules.json not found in any archive.")
    return None
    
def get_program_jsons_bulk(target_programs, sources):
    data = {}

    if target_programs == 'all':
        for source in sources:
            try:
                with zipfile.ZipFile(source, 'r') as zf:
                    for name in tqdm(zf.namelist(), desc=f"Reading {source}"):
                        if name.endswith('_explored_schedules.json'):
                            prog_name = name.split('/')[0]
                            if prog_name not in data:
                                with zf.open(name) as f:
                                    data[prog_name] = json.load(f)
            except FileNotFoundError:
                continue
    else:
        remaining = set(target_programs)

        for source in sources:
            if not remaining:
                break

            try:
                with zipfile.ZipFile(source, 'r') as zf:
                    for target_program in list(remaining):
                        try:
                            with zf.open(f"{target_program}/{target_program}_explored_schedules.json") as f:
                                data[target_program] = json.load(f)
                                remaining.remove(target_program)
                        except KeyError:
                            pass
            except FileNotFoundError:
                continue

        for target_program in remaining:
            print(f"{target_program} not found in any archive.")

    return data



def convert_jsonl_gz_to_zip(input_file, output_zip):
    # Dictionary to keep track of filename counts to handle duplicates
    name_counts = {}

    with gzip.open(input_file, 'rt', encoding='utf-8') as f_in, \
         zipfile.ZipFile(output_zip, 'w', zipfile.ZIP_STORED) as z_out:
        
        for line_number, line in tqdm(enumerate(f_in)):
            if not line.strip():
                continue

            try:
                data = json.loads(line)
                
                # Extract the filename from 'program_name'
                # Fallback to a generic name if key is missing
                base_name = data.get('program_name', f'entry_{line_number}')
                
                # Sanitize filename (remove characters invalid in file systems)
                safe_name = "".join([c for c in base_name if c.isalnum() or c in (' ', '.', '_', '-')]).strip()
                
                # Handle Duplicate Names
                if safe_name in name_counts:
                    name_counts[safe_name] += 1
                    filename = f"{safe_name}_{name_counts[safe_name]}.json"
                else:
                    name_counts[safe_name] = 0
                    filename = f"{safe_name}.json"

                # Write the JSON string into the zip file
                # json.dumps converts the dict back to a formatted string
                z_out.writestr(filename, json.dumps(data, indent=4))
                
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON on line {line_number + 1}")

    print(f"Successfully created {output_zip}")

# def get_program_cpp_bulk(program_names='all'): # commented out for now because we are only using looperSet zip and not the RAW_DATA_ZIP_FILES, it's not used anywhere for now
#     """
#      program_names can either be all or a list
#     """
#     result = {}
#     with zipfile.ZipFile(LOOPERSET_CPPS_ZIP, "r") as zf:
#         if program_names != 'all':
#             # direct lookups (O(len(program_names)) ; avoids scanning whole zip)
#             nameset = set(program_names)
#             for prog in tqdm(nameset):
#                 path = f"looperset_generators/{prog}_generator.cpp"
#                 try:
#                     data = zf.read(path)
#                 except KeyError:
#                     continue  # missing entry -> skip
#                 result[prog] = data.decode("utf-8", errors="replace")
#             return result

#         # no filter: scan entries once, match by prefix/suffix and simple slicing
#         for name in tqdm(zf.namelist()):
#             middle = name[len("looperset_generators/"):-len('_generator.cpp')]
#             # reject nested paths and empty names
#             if not middle or "/" in middle:
#                 continue
#             result[middle] = zf.read(name).decode("utf-8", errors="replace")
#     return result
    
def get_program_cpp(prog_name, sources):
    for source in sources:
        try:
            with zipfile.ZipFile(source, "r") as z:
                actual_path = f"{prog_name}/{prog_name}_generator.cpp"
                return z.read(actual_path).decode("utf-8")
        except KeyError:
            continue
        except FileNotFoundError:
            continue

    print(f"{prog_name}_generator.cpp not found in any archive.")
    return None

def get_program_init_sidecar(prog_name, sources):
    """Return the PolyBench init sidecar content for a program, or None.

    The sidecar (`{prog_name}/{prog_name}_init.h`, generated by
    polybench_tiramisu's generate_polybench_init_sidecars.py) ships in the
    same archive as the generator .cpp. Its presence is what marks a
    program as a PolyBench benchmark: TiraLib's PolybenchHarness is then
    used for execution-time measurement. Absence is normal (non-PolyBench
    program) and returns None silently.
    """
    for source in sources:
        try:
            with zipfile.ZipFile(source, "r") as z:
                return z.read(f"{prog_name}/{prog_name}_init.h").decode("utf-8")
        except KeyError:
            continue
        except FileNotFoundError:
            continue
    return None

def load_pickle(path: str):
    """Load a python object from a pickle file."""
    with open(path, "rb") as f:
        return pickle.load(f)
    
def load_json(path: str):
    """Load a python dict from a json file."""
    with open(path, "r") as f:
        return json.load(f)

def dump_json(d, path):
    with open(path, "w") as f:
        return json.dump(d,f)

def dump_pickle(d,path):
    with open(path, 'wb') as f:
        return pickle.dump(d,f)