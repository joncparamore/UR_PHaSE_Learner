#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jul 27 09:19:19 2026

@author: joncparamore
"""

# %% import packages
import os
from collections import defaultdict
from math import exp, log
import itertools
from itertools import product
import numpy as np
import scipy.optimize
import pandas as pd
from pathlib import Path

# %% import data
os.chdir("/Users/joncparamore/Github/UR_PHaSE_Learner") 
#Set directory to appropriate location
# Directory containing this Python file
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    # Fallback for notebooks / interactive sessions
    SCRIPT_DIR = Path.cwd()
#Fill dataset dictionary with forms from data
#tagged_data is a dictionary that associates ordered pairs of morpheme tags with their surface forms. 
# (Stem-tag, Suffix-tag) : Surface-Form
def data_import_prep(filename):
    with open (filename, "r", encoding = "utf-8") as myfile:
        data = [line.replace('\ufeff', '') for line in myfile.read().splitlines()]
    inp_out = {}
    for x in data:
        parts = x.split(',"')
        surface_form = parts[0]
        tags = parts[1].replace('"', '').replace('(', '').replace(')', '').split(',')
        pair = (int(tags[0]), int(tags[1]))
        inp_out[(pair[0], pair[1])] = surface_form
    return inp_out
tagged_data = data_import_prep(SCRIPT_DIR/'pan_data.csv')

#import entire IPA feature list
IPA_segs = pd.read_csv(SCRIPT_DIR/"IPA_segment_feature_vals.csv", index_col = 1)
            
#%% create feature flipping function
#find features that generate minimal pair segments
def contrastive_features(df):
    features = [col for col in df.columns if col != "ipa"]
    segments = list(df.index)
    
    contrastive_features = defaultdict(set)
    
    #iterate over every combination of 2 segments
    for seg1, seg2 in itertools.combinations(segments, 2):
        seg1_feat_vals = df.loc[seg1]
        seg2_feat_vals = df.loc[seg2]
        
        #create a list of features that don't match between the two segments
        diffs = []
        for f in features:
            if seg1_feat_vals[f] != seg2_feat_vals[f]:
                diffs.append(f)
        
        if len(diffs) == 1:
            f = diffs[0]
            values = {seg1_feat_vals[f], seg2_feat_vals[f]}

            if values == {'+', '-'}:
                contrastive_features[f].add((seg1, seg2))
    return contrastive_features
minimal_pair_segs = contrastive_features(IPA_segs) #create dictionary with key = feature and value = list of 2-tuples of minimal_pair_segments

# build feature mapping dictionary with key = segment and val = a dict of {feature:seg} key value pairs
def feature_map(minimal_pair_segs):
    feat_map = defaultdict(dict)
    for feat in minimal_pair_segs:
        for (seg1, seg2) in minimal_pair_segs[feat]:
            feat_map[seg1][feat] = seg2
            feat_map[seg2][feat] = seg1
    return feat_map
feat_map = feature_map(minimal_pair_segs)
del minimal_pair_segs
# %% Generate Potential URs and UR to SR candidates
#function to flip a specified segment for a specified feature
def feature_flip(segment, feature, feat_map):
    flipped_seg = feat_map.get(segment, {}).get(feature)
    if flipped_seg is None:
        return segment, False
    return flipped_seg, True
#num_disparities: how many disparities in a UR→SR mapping are permitted for a morpheme
#tagged_data: dictionary with (stemID, sufID) as keys and surface_form string as value
#prom_features: list of features (in string format) that cause high violations
def UR_generation(num_disparities, tagged_data, prom_features):
    #create an empty dictionary
    URs = defaultdict(set)
    # num_disparities: allow up to num_disparities FEATURE-FLIP steps total across the word
    # where each feature flip counts as 1 disparity, and multiple flips may apply to the same segment.

    def compositions(num_disparities, num_segments_in_morpheme):
        """this function calculates all possible ways to distribute num_disparities across
        a morpheme made up of num_segments_in_morpheme segments"""
        if num_segments_in_morpheme == 1:
            yield (num_disparities,)
        else:
            for i in range(num_disparities + 1):
                for rest in compositions(num_disparities - i, num_segments_in_morpheme - 1):
                    yield (i,) + rest

    def build_reach_cache(segment_inventory, num_disparities, prom_features, feat_map):
        """reach_cache[seg][d] = segments whose MINIMUM flip distance from seg is exactly d
        Each step is one application of feature_flip(current_seg, feature, feat_map)."""
        #initialize dictionary to store the segments that can be reached with num_diparities changes from the starting segment (seg0)
        reach_cache = {}
        
        for seg0 in segment_inventory:
            reach = {0: {seg0}}
            seen = {seg0}  # segments already reached at smaller distances
            
            frontier = {seg0} #generate set of segments from which to expand our feature flips
            for d in range(1, num_disparities + 1):
                new_frontier = set() #generate an empty set to add newly flipped segments to
                #iterate over all of segments generated at the previously level of disparities
                for prev in frontier:
                    #generate and store single feature flips for those segments to new_frontier
                    for feat in prom_features:
                        nxt, changed = feature_flip(prev, feat, feat_map)
                        if changed:
                            new_frontier.add(nxt)
                
                #only keep genuinely new segments in the new frontier of segments for num_disparities, d
                new_frontier -= seen
                reach[d] = new_frontier
                
                #update all the segments that have been seen (seen) and the segments that were just seen in this round (frontier)
                seen |= new_frontier
                frontier = new_frontier
                
            reach_cache[seg0] = reach
        return reach_cache

    def add_exactly_n_disparity_word_candidates(base_string, num_disparities, reach_cache, UR_set):
        """Adds candidates exactly n flips away in total, distributing flips across positions.
        Multiple flips can be spent on one position; each flip counts as 1 disparity."""
        base_segs = list(base_string)  # your current char-by-char assumption
        num_segments_in_morpheme = len(base_segs)

        # allocate num_disparities flips across num_segments_in_morpheme positions (including multiple flips on one position)
        for allocations in compositions(num_disparities, num_segments_in_morpheme):
            choices_per_pos = []
            ok = True
            
            # For each position i, get all segments reachable in exactly allocations[i] flips
            for i, steps in enumerate(allocations):
                base_seg = base_segs[i]
                opts = reach_cache.get(base_seg, {}).get(steps, set())
                
                # If this segment can't support that many flips, this allocation is impossible
                if not opts:
                    ok = False
                    break
                
                choices_per_pos.append(list(opts))
            
            if not ok:
                continue
            
            # Cartesian product over positions to build full-string UR candidates
            for picked in product(*choices_per_pos):
                UR_set.add("".join(picked))
    
    # Build reachability cache once (reused for every word)
    reach_cache = build_reach_cache(IPA_segs.index, num_disparities, prom_features, feat_map)

    # iterate over tagged data and add all surface alternations + exactly-n-disparity forms
    for (stem, suff), surface_form in tagged_data.items():

        if suff == 0:
            URs[suff].add('')
            stem_surface = surface_form
            
            for d in range(0, num_disparities + 1):
                add_exactly_n_disparity_word_candidates(stem_surface, d, reach_cache, URs[stem])

        elif suff == 1:
            URs[suff].add('ʋā')
            #base_suff = 'ʋā'

            #for d in range(0, num_disparities + 1):
                #add_exactly_n_disparity_word_candidates(base_suff, d, reach_cache, URs[suff])

            stem_surface = surface_form[:-2]

            for d in range(0, num_disparities + 1):
                add_exactly_n_disparity_word_candidates(stem_surface, d, reach_cache, URs[stem])

    # make each UR equally probable for a given morpheme
    for morpheme, UR_Cands in URs.items():
        n_cands = len(UR_Cands)
        URs[morpheme] = {UR: 1 / n_cands for UR in UR_Cands}

    return dict(URs)
#below three lines are for testing to see how the above function operates
#Potential_0_disparity_URs = UR_generation(0, tagged_data, IPA_segs.columns)
#Potential_1_disparity_URs = UR_generation(1, tagged_data, ['nasal'])#, 'round'])
#Potential_2_disparity_URs = UR_generation(2, tagged_data, pan_segment_feature_vals.columns)

def SR_candidate_generator_from_UR(stemUR, suffUR, feat_map):  
    candset = []
    UR = f"{stemUR}{suffUR}"
    #creat list of symbols for SR
    UR_list = list(UR)
    prom_features = ['nasal', 'round']
    
    #Generate all potential candidates by flipping prom_features for each segment
    # Step 1) Find positions where a flip is possible, and store the flipped result
    flippable = defaultdict(list)  # dict of flippable[position][[seg1, seg2, etc.]]
    max_flips = len(prom_features)
    for i, seg in enumerate(UR_list):
        #intialize variable to store all possible segments for position i in the UR
        reach = {seg} #a set with just seg
        seen = {seg} #a set with just seg
        
        frontier = {seg} #a set with just seg.. #generate set of segments from which to expand our feature flips (same as seen for this initial flip)
        for d in range(1, max_flips + 1):
            new_frontier = set() #generate an empty set to add newly flipped segments to
            #iterate over all of segments generated at the previously level of disparities
            for prev in frontier:
                #generate and store single feature flips for those segments to new_frontier
                for feat in prom_features:
                    nxt, changed = feature_flip(prev, feat, feat_map)
                    if changed:
                        new_frontier.add(nxt)
            
            #only keep genuinely new segments in the new frontier of segments for num_disparities, d
            new_frontier -= seen
            #if not new_frontier:
                #break
            reach |= new_frontier
            
            #update all the segments that have been seen (seen) and the segments that were just seen in this round (frontier)
            seen |= new_frontier
            frontier = new_frontier
        
        #add all segments possible in position i to the flippable dict.
        flippable[i] = list(reach)
    
    # Step 2) generate candidates by combining all possible segments across all i positions in current cand
    #iterate over every position and new segment combination
    positions = sorted(flippable)
    possible_segs = [flippable[i] for i in positions]
    #unpack possible segs into [seg1, seg2, etc.], [seg1, ...], [seg1, seg2,seg3], ...
    #construct all possible combos
    for combo in product(*possible_segs):
        combo_str = ''.join(combo)
        candset.append(combo_str)
        
    return candset
#test = SR_candidate_generator_from_UR('sI', 'ʋā', feat_map)
# %% Define constraints and violations
#List of the names of the constraints used in this simulation
CONSTRAINTS = "Sprd-L *NasObs *NasLat *NasG *NasV *VN IDnas IDFin(nas) ID(nas)/_V(-nas) IDrd *LowRd".split()# IDVoc".split()
#Whether the constraints are faithfulness (f) or markedness (m), ties to whether they are biased high or low.  
CONTYPE="m m m m m m f f cf f m".split() #"f".split()
#setting all markedness constraints set to phonotactic values and f constraints to 0
initial_WEIGHTS = [0, 100, 100, 0, 0, 100, 0, 0, 0, 0, 100] #, 0]
#define dictionary where each markedness constraint is defined by its associated feature
con_feats_dict = {'Sprd-L': {'nasal'}, 
                  '*NasObs': {'nasal'},
                  '*NasLat': {'nasal'},
                  '*NasG': {'nasal'},
                  '*NasV': {'nasal'},
                  '*VN': {'nasal'}, 
                  '*LowRd': {'round', 'low'}}

####Constraint Violations definitions
#defining nasal and obstruent categories for quick vios lookup
NASAL = []
OBS = []
ROUND = []
LOWROUND = []
VOWEL = []
GLIDE = []
NASALC = []
NASALV = []
#set of nasal laterals
NASALLAT = []
for segment, row in IPA_segs.iterrows():
    if row["nasal"] == '+':
        NASAL.append(segment)
    if row['sonorant'] == '-':
        OBS.append(segment)
    if row['round'] == '+':
        ROUND.append(segment)
    if row['round'] == '+' and row['low'] == '+':
        LOWROUND.append(segment)
    if row['vocalic'] == '+' and row['syllabic'] == '-':
        GLIDE.append(segment)
    if row['nasal'] == '+' and row['vocalic'] == '-' and row['lateral'] == '-' and row['sonorant'] == '+':
        NASALC.append(segment)
    if row['nasal'] == '+' and row['lateral'] == '+':
        NASALLAT.append(segment)
    if row['nasal'] == '+' and row['syllabic'] == '+':
        NASALV.append(segment)
    if row['vocalic'] == '+' and row['syllabic'] == '+':
        VOWEL.append(segment)
#Function that determines violations for each word for all constraints in model
#inputs are the stem UR, suffix UR, and the associated SR with correspondence relations of UR-SR segments
#output is a list of violations for the markedness constraints..e.g., [1, 2, 0, 0, etc.]
def vios(stemUR, suffUR, surface_form):
    UR = f"{stemUR}{suffUR}"
    SR = surface_form

    #create list to track violations
    violations = []
    
    ####Sprd-L
    #For every occurrence of a (+nas) feature in a prosodic word, if that (+nas) feature is dominated by some segment, 
    #assign a violation for every segment to the left of that segment in the prosodic word that does not dominate the same (+nas) feature.
    #define variable to hold number of violations
    SprdL = 0
    i = 0
    n = len(SR)
    
    while i < n:
        #step 1) skip oral segments
        if SR[i] not in NASAL:
            i += 1
            continue
        
        #step 2) define the left and right edges of the nasal block
        L = i
        R = i
        while R + 1 < n and SR[R+1] in NASAL:
            R += 1
        
        #step 3) penalize all segments to the left of the block's left edge
        for j in range(0, L):
            SprdL += 1
        
        #step 4) begin the search for the next nasal block
        i = R + 1
                    
    #append number of violations of Sprd-L to the violation vector, violations
    violations.append(SprdL)
    
    ####*NasObs
    #Assign a violation for every obstruent or liquid that is nasal.     
    #define variable to hold number of violations
    StarNasObs = 0
    #iterate over every segment in the word
    for seg in range(len(SR)):
        current_seg = SR[seg]
        if current_seg in NASAL and current_seg in OBS:
            StarNasObs += 1
    #append number of violations of StarNasObs to the violation vector, violations
    violations.append(StarNasObs)
    
    ####*NasLat
    #Assign a violation for every obstruent that is nasal.     
    #define variable to hold number of violations
    StarNasLat = 0
    #iterate over every segment in the word
    for seg in range(len(SR)):
        current_seg = SR[seg]
        if current_seg in NASALLAT:
            StarNasLat += 1
    #append number of violations of StarNasLat to the violation vector, violations
    violations.append(StarNasLat)
    
    ####*NasG
    #Assign a violation for every glide that is nasal.      
    #define variable to hold number of violations
    StarNasG = 0
    #iterate over every segment in the word
    for seg in range(len(SR)):
        current_seg = SR[seg]
        if current_seg in GLIDE and current_seg in NASAL:
            StarNasG += 1
    #append number of violations of StarNasG to the violation vector, violations
    violations.append(StarNasG)
    
    ####*NasV
    ##Assign a violation for every nasal vowel.
    #define variable to hold number of violations
    StarNasV = 0
    #iterate over every segment in the SR
    for seg in range(len(SR)):
        current_seg = SR[seg]
        if current_seg in NASALV:
            StarNasV += 1
    #append number of violations of StarNasV to the violation vector, violations
    violations.append(StarNasV)
    
    ####*VN
    #Assign a violation for every oral vowel that occurs before a nasal consonant
    #define variable to hold number of violations
    StarVN = 0
    #iterate over every segment in the word
    for seg in range(1, len(SR)):
        if SR[seg-1] in VOWEL and SR[seg-1] not in NASAL and SR[seg] in NASALC:
            StarVN += 1
    #append number of violations of *VN to the violation vector, violations
    violations.append(StarVN)
    
    ####ID(nas)
    #For every segment, A, assign a violation if the output value for the (nasal) feature dominated by A 
    #does not match the input value for the (nasal) feature dominated by A.
    #define variable to hold number of violations
    IDnas = 0
    #iterate over every segment in the UR
    for i in range(len(UR)):
            UR_segment = UR[i] #defining what the current UR segment is
            output_segment = SR[i]
            #check for violations of ID(nas)
            if (UR_segment not in NASAL and output_segment in NASAL) or (UR_segment in NASAL and output_segment not in NASAL):
                IDnas += 1         
    #append number of violations of ID(nas) to the violation vector, violations
    violations.append(IDnas)
    
    ####IDFin(nas)
    #For every segment, A, assign a violation if the output value for the (nasal) feature dominated by A 
    #does not match the input value for the (nasal) feature dominated by A in the final position of a prosodic word.
    #define variable to hold number of violations
    IDfinnas = 0
    wordfinal_segment = len(UR) - 1
    #iterate over every segment in the UR
    UR_segment = UR[wordfinal_segment] #defining what the word-final UR segment is
    output_segment = SR[wordfinal_segment]
    #check for violations of IDFin(nas)
    if (UR_segment not in NASAL and output_segment in NASAL) or (UR_segment in NASAL and output_segment not in NASAL):
        IDfinnas += 1
    #append number of violations of IDFin(nas) to the violation vector, violations
    violations.append(IDfinnas)
    
    ####ID(nas)/_V(-nas)
    #Let A be a segment that occurs before an oral vowel, __V(-nasal), in the input. 
    #Assign one violation if the output correspondent of A does not have the same specifications for (nasal) as A.
    #define variable to hold number of violations
    IDnas_Voral = 0
    #iterate over every segment in the UR
    for i in range(len(UR)):
            UR_segment = UR[i] #defining what the current UR segment is
            if i != wordfinal_segment:
                following_UR_segment = UR[i+1]
                output_segment = SR[i] #defining corresponding output segment
                #check for violations of ID(nas)/_V(-nas)
                if (following_UR_segment in VOWEL) and (following_UR_segment not in NASAL) and (output_segment in NASAL):
                    IDnas_Voral += 1
    #append number of violations of IDnas_Voral to the violation vector, violations
    violations.append(IDnas_Voral)  
    
    ####ID(rd)
    #For every segment, A, assign a violation if the output value for the (round) feature dominated by A 
    #does not match the input value for the (round) feature dominated by A.
    #define variable to hold number of violations
    IDrd = 0
    #iterate over every segment in the UR
    for i in range(len(UR)):
            UR_segment = UR[i] #defining what the current UR segment is
            output_segment = SR[i]
            #check for violations of ID(nas)
            if (UR_segment not in ROUND and output_segment in ROUND) or (UR_segment in ROUND and output_segment not in ROUND):
                IDrd += 1         
    #append number of violations of ID(nas) to the violation vector, violations
    violations.append(IDrd)
    
    ####*LowRd
    ##Assign a violation for every low round vowel that appears on the surface.
    #define variable to hold number of violations
    StarLowRd = 0
    #iterate over every segment in the SR
    for i in range(len(SR)):
        output_segment = SR[i]
        if output_segment in LOWROUND:
            StarLowRd += 1
    #append number of violations of StarLowRd to the violation vector, violations
    violations.append(StarLowRd)
    
    ####ID(voc)
    #For every segment, A, assign a violation if the output value for the (vocalic) feature dominated by A 
    #does not match the input value for the (vocalic) feature dominated by A.
    #define variable to hold number of violations
    #IDvoc = 0
    #iterate over every segment in the UR
    #for i in range(len(UR)):
     #       UR_segment = UR[i] #defining what the current UR segment is
      #      output_segment = SR[i]
            #check for violations of ID(nas)
       #     if (UR_segment not in VOWEL and output_segment in VOWEL) or (UR_segment in VOWEL and output_segment not in VOWEL):
        #        IDvoc += 1         
    #append number of violations of ID(voc) to the violation vector, violations
    #violations.append(IDvoc)
    
    return violations
#vios('sɑ', 'ʋā', 'sāVā')

# %%define the expectation and maximization steps in the EM algorithm
#define the e-step
#helper function to calculate MaxEnt Value Probabilities for each UR to SR mapping
def MaxEnt_val_prob(stemUR, suffUR, w, prom_features):
    
    #generate a bunch of additional SR candidates using candidates function
    SR_candset=SR_candidate_generator_from_UR(stemUR, suffUR, feat_map)
    
    #initialize total harmony score across all candidates (this is Z in Hayes & Wilson (2008))
    htotal=0
    
    #initialize dictionary to store harmony score for each SR candidate
    max_ent_val_prob={}
    
    #initialize dictionary to store violations for each candidate
    vios_dict = {}
	#For each candidate find the harmony score and add it to the total harmony score of all candidates.
    for candidate in SR_candset:
        harmonyscore = 0
        violations = vios(stemUR, suffUR, candidate)
        vios_dict[candidate] = violations
        for i in range(len(violations)):
            harmonyscore += w[i]*(violations[i])
        max_ent_val_prob[candidate] = exp(-harmonyscore)
        htotal += max_ent_val_prob[candidate]
    
    #Calculate the probability for each candidate
    for candidate in max_ent_val_prob: 
        max_ent_val_prob[candidate] = max_ent_val_prob[candidate] / htotal #calculate MaxEnt P(x)
            
    #return the maxent ent probability values of the correct SR
    return max_ent_val_prob, vios_dict

#prior_URs: a nested dictionary with {UR_id: {UR1: prob, UR2:prob, etc}} as the structure
def e_step(prior_URs, w, tagged_data, prom_features):
    #initialize dict for storing joint posteriors over URs for each surface form
    joint_posteriors = defaultdict(dict)
    #create dictionary to store marginalized UR probabilities across surface forms. Structure: {morphemeID: {UR1:marg_prob, UR2:marg_prob, ...}}
    exp_counts = defaultdict(lambda: defaultdict(float))
    
    #variable to calculate total log likelihood of surface forms across all potential URs
    SR_log_lik = {}
    
    #iterate over every surface form in the provided data
    for (stemID, suffID), SR in tagged_data.items():
        #initialize a variable to calculate the marginal for this SR
        marginal_prob = 0
        #initialize a dictionary to store the joint numerator of the below stemUR, suffUR pairs
        joint_numerator = {}
        #iterate over every stemUR, suffixUR combination in all potential URs to calculate their joint_prior*SR_likelihood (numerator) and find the marginal_prob
        for stemUR, prob_stem in prior_URs[stemID].items():
            for suffUR, prob_suff in prior_URs[suffID].items():
                #calculate the prior UR probability of the current combo
                prior_UR_prob = prob_stem * prob_suff
                MaxEnt_Probs, violations = MaxEnt_val_prob(stemUR, suffUR, w, prom_features)
                for candidate, prob in MaxEnt_Probs.items():
                    if prior_UR_prob > .1 and prob > .03:
                        candidate_type = "OBSERVED" if candidate == SR else "competitor"
                        print(f"UR /{stemUR}{suffUR}/ → "
                              f"{candidate_type} [{candidate}]: {prob:.3f}")
                SR_likelihood = MaxEnt_Probs[SR]
                numerator = SR_likelihood * prior_UR_prob
                joint_numerator[(stemUR, suffUR)] = numerator
                marginal_prob += numerator
        SR_log_lik[SR] = log(max(marginal_prob, 1e-300))
        
        #iterate over  each stemUR, suffUR pair in the joint_numerator dict.
        for (stemUR_i, suffUR_i), numerator in joint_numerator.items():
            #calculate their joint posterior
            joint_posterior = numerator / marginal_prob
            #store joint posterior of each stemUR and suffUR pair
            joint_posteriors[(stemID, suffID)][(stemUR_i, suffUR_i)] = joint_posterior
            #add this joint posterior to each URs marginalized values (i.e., sum over all suffUR values for stemUR to get marginalized prob of stemUR (and viceversa)
            exp_counts[stemID][stemUR_i] += joint_posterior
            exp_counts[suffID][suffUR_i] += joint_posterior
        
    #normalize posteriors per morpheme so that potent_UR probs for each morpheme sum to 1
    Posterior_URs = defaultdict(dict)
    for morphemeID in prior_URs:
        total = sum(exp_counts[morphemeID].values())
        for potential_UR in prior_URs[morphemeID]:
            Posterior_URs[morphemeID][potential_UR] = exp_counts[morphemeID].get(potential_UR, 0.0) / total
         
    return Posterior_URs, joint_posteriors, SR_log_lik  
#prior function
#SIGMAM is a constant that represents the plasticity of markedness constraints, the higher SIGMAM, the more markedness constraints can move.
SIGMAM=10
#SIGMAF does the same thing for faithfulness constraints.
SIGMAF=15
#SIGMACF does the same thing for contextual faithfulness constraints
SIGMACF = 10
#mbias is the constraint weight that markedness constraints are biased towards---meant to be high, in order to cause restrictiveness
mbias=100
#cfbias is the constraint weight that contextual faithfulness constraints are biased towards --also meant to be high to cause restrictiveness
cfbias = 100
def prior(w):
    total=0
    #sigma is used as a s
    for i in range(len(w)):
        weight = w[i]
        if CONTYPE[i] == 'f':
            total += weight**2 / (2 * SIGMAF**2)
        elif CONTYPE[i] == 'cf':
            total += (weight - cfbias)**2 / (2 * SIGMACF**2)
        else:
            total += (weight - mbias)**2 / (2 * SIGMAM**2)
    return total

def m_step(joint_posteriors, w, tagged_data, prom_features):
    #step1: find the expected negative log likelihood of the data
    E_NLL = 0

    for (stemID, suffID), SR in tagged_data.items():
        for (stemUR, suffUR), joint_prob in joint_posteriors[(stemID, suffID)].items():
            MaxEnt_Probs, violations = MaxEnt_val_prob(stemUR, suffUR, w, prom_features)
            SR_likelihood = max(MaxEnt_Probs[SR], 1e-300) #choose value that's higher (prevents log(0))
            E_NLL += -joint_prob*log(SR_likelihood)

    #Step2: compute the loss function, made up of the ENLL and the prior on weights
    loss = E_NLL + prior(w)
    
    #step3: find the gradient (num_observed_violations - num_expected_violations) vector of the constraints.
    #initialize gradient vector
    grad = np.zeros(len(w))
    #initialize vectors of observed and expected violations for calculating by-constraint gradients
    observed_vios = [0 for i in range(len(w))]
    expected_vios = [0 for i in range(len(w))]

    #iterate over all SR forms
    for (stemID, suffID), SR in tagged_data.items():
        #iterate over all UR combinations that lead to that SR
        for (stemUR, suffUR), joint_prob in joint_posteriors[(stemID, suffID)].items():
            
            #compute observed violations for each UR-SR mapping
            Obs_vios = vios(stemUR, suffUR, SR)
            #calculate the MaxEnt Probability and violations of all potential candidates for the stemUR, suffUR
            MaxEnt_Probs, violations = MaxEnt_val_prob(stemUR, suffUR, w, prom_features)
            for i in range(len(w)):
                #sum total observed violations of each constraint
                observed_vios[i] += Obs_vios[i] * joint_prob
                
            #iterate over candset
            for candidate_string, cand_prob in MaxEnt_Probs.items():
                #compute their expected number of violations for this constraint
                Exp_vios = violations[candidate_string]
                for i in range(len(w)):
                    #add those expected violations to the total exoected violations of each constraint
                    expected_vios[i] += Exp_vios[i] * cand_prob * joint_prob
    
    for i in range(len(w)):
        
        #determine prior of ith constraint
        #find the gradient of the prior and add it to the sum of the gradient of the objective
        wi = w[i]
        if CONTYPE[i] == 'f':
            prior_grad = wi / (SIGMAF**2)
        elif CONTYPE[i] == 'cf':
            prior_grad = (wi - cfbias) / (SIGMACF**2)
        else:
            prior_grad = (wi - mbias) / (SIGMAM**2)
        
        #subtract expected violations from observed violations, storing in a list of obs-exp for each constraint.
        grad[i] = observed_vios[i] - expected_vios[i] + prior_grad
        
    grad = np.asarray(grad)
    
    #return the array of obs-exp values.
    return loss, grad

# %% initialize the em loop for converging on optimal UR probabilities and constraint weights for the current set of URs  

#main em loop function   
def em_loop(initial_w, tagged_data, num_UR_disparities, prom_features, max_em_iters=100, tol_post=1e-8):
    #step 1: memoization of m_step for loss and gradient
    #intialize an m_step cache
    m_cache = {"w": None, "loss": None, "grad": None}
    #define the function that populates the cache
    def m_step_cached(joint_posteriors, w, tagged_data, prom_features):
        #check if the m_cache is populated and if the w and m_cache[w] arrays are equal
        if m_cache["w"] is not None and np.array_equal(w, m_cache["w"]):
            return m_cache["loss"], m_cache["grad"]
        
        loss, grad = m_step(joint_posteriors, w, tagged_data, prom_features)
        m_cache["w"] = w.copy()
        m_cache["loss"] = loss
        m_cache["grad"] = grad
        return loss, grad
        
    #helper functions and variables to be used when running m-step
    def obj(w, joint_posteriors, tagged_data):
        loss, grad = m_step_cached(joint_posteriors, w, tagged_data, prom_features)
        return loss

    def jac(w, joint_posteriors, tagged_data):
        loss, grad = m_step_cached(joint_posteriors, w, tagged_data, prom_features)
        return grad
    def printstuff(values, title=None, per_line=4):
        """
        values: array-like (weights or gradients)
        title: optional header string
        per_line: how many constraints per printed line
        """
        if title:
            print(title)

        line = ""
        for i in range(len(initial_WEIGHTS)):
            line += f"{CONSTRAINTS[i]:<20} {values[i]:>8.2f}    "
            if (i + 1) % per_line == 0:
                print(line)
                line = ""
        print(line)
           
    #initialize value for tracking how many iterations in the m-step optimiazation have occurred
    prev = {'i':0}
    def make_callback(joint_posteriors, tagged_data):
        def callback(xk):
            prev["i"] += 1
            loss = obj(xk, joint_posteriors, tagged_data)
            grad = jac(xk, joint_posteriors, tagged_data)
    
            print("\n" + "="*60)
            print(f"EM ITERATION {em_iter+1}, ITERATION {prev['i']}, {num_UR_disparities}-disparity learning")
            print(f"Loss: {loss:.6f}")
            print(f"Gradient norm: {np.linalg.norm(grad):.6f}")
            printstuff(xk, title="Constraint Weights:")
        return callback 
    
    initial_UR_priors = UR_generation(num_UR_disparities, tagged_data, prom_features)
    
    #initialize params
    curr_w = np.array(initial_w, dtype=float).copy()
    priors_curr = initial_UR_priors
    
    joint_posteriors_prev = None  # nothing to compare to in initial round
    
    
    #step2: run the  em loop
    #Create bounds for the optimize algorithm (don't let constraints or frequencies get negative or weights get above 100)
    wbound = (0, 100)
    weight_bounds = [wbound] * len(curr_w)
    
    for em_iter in range(max_em_iters):
        #step2.1: run the e-step to get UR posteriors for m-step
        ur_posteriors, joint_posteriors_curr, SR_log_lik = e_step(priors_curr, curr_w, tagged_data, prom_features)
        for morphemeID, ur_dict in ur_posteriors.items():
            print(f"Morpheme {morphemeID}:")
            for UR, prob in ur_dict.items():
                print(f"  {UR:<10}  {prob:.6f}")
        for SR, log_lik in SR_log_lik.items():
            prob_SR = np.exp(log_lik)  # P(D | grammar)
            print(f"P({SR:<10} | Grammar): {prob_SR:.2f}")
        #check for convergence
        if joint_posteriors_prev is not None:
            # max absolute change across all data points and UR combos
            maxdiff = 0.0
            for key in joint_posteriors_curr:
                curr_dict = joint_posteriors_curr[key]
                prev_dict = joint_posteriors_prev[key]
                # union of UR-combo keys
                for urcombo in set(curr_dict) | set(prev_dict):
                    maxdiff = max(maxdiff, abs(curr_dict.get(urcombo, 0.0) - prev_dict.get(urcombo, 0.0)))

            if maxdiff < tol_post:
                print(f"EM converged (posterior maxdiff {maxdiff:.2e}) at iter {em_iter+1}")
                return ur_posteriors, curr_w, SR_log_lik

        joint_posteriors_prev = joint_posteriors_curr
        
        #step2: m-step
        prev['i'] = 0  # reset callback counter
        cb = make_callback(joint_posteriors_prev, tagged_data)
        #reset m_cache
        m_cache["w"] = None
        m_cache["loss"] = None
        m_cache["grad"] = None
        res = scipy.optimize.minimize(
            fun = obj,
            x0 = curr_w,
            args = (joint_posteriors_prev, tagged_data),
            method = 'SLSQP',
            bounds = weight_bounds,
            jac = jac,
            callback = cb,
            options = {'maxiter':1000,'ftol':1e-6, 'eps':1e-5, 'disp': True})
    
        next_w = res.x
        curr_w = next_w
        priors_curr = ur_posteriors
    
    print("Reached max_em_iters without convergence.")
    return priors_curr, next_w, SR_log_lik

# %% serial disparity search
def serial_disparity_search(w, tagged_data, max_em_iters = 100, tol_post = 1e-8):
    num_UR_disparities = 0
    prom_features = set()
    num_low_lik_SRs = 17
    zero_disp_const_vals = None
    zero_disp_UR_probs = None
    zero_disp_SR_lik = None
    violated_cons = set()
    
    while num_low_lik_SRs > 0:
        num_low_lik_SRs = 0
        optimized_UR_probs, optimized_weights, SR_likelihood_dict = em_loop(w, tagged_data, num_UR_disparities, prom_features, max_em_iters, tol_post)
        # store 0-disparity results
        if num_UR_disparities == 0:
            zero_disp_const_vals = optimized_weights
            zero_disp_UR_probs = optimized_UR_probs
            zero_disp_SR_lik = SR_likelihood_dict
        for SR, log_lik in SR_likelihood_dict.items():
            if np.exp(log_lik) < .95:
                num_low_lik_SRs += 1
        if num_low_lik_SRs == 0:
            print("\n=== 0-Disparity Results ===")
            for SR, log_lik in zero_disp_SR_lik.items():
                print(f"P({SR:<10} | Grammar): {np.exp(log_lik):.2f}")

            line = ""
            for i in range(len(zero_disp_const_vals)):
                line += f"{CONSTRAINTS[i]:<20} {zero_disp_const_vals[i]:>8.2f}    "
                if (i + 1) % 4 == 0:
                    print(line)
                    line = ""
            if line:
                print(line)
            print("\n=== 1-DISPARITY RESULTS ===")
            for SR, log_lik in SR_likelihood_dict.items():
                prob_SR = np.exp(log_lik)  # P(SR | grammar)
                print(f"P({SR:<10} | Grammar): {prob_SR:.2f}")
            line = ""
            per_line = 4
            for i in range(len(optimized_weights)):
                line += f"{CONSTRAINTS[i]:<20} {optimized_weights[i]:>8.2f}    "
                if (i + 1) % per_line == 0:
                    print(line)
                    line = ""
            if line:
                print(line)
            
            print(f"{num_UR_disparities}-disparity URs yielded sufficient likelihood")
            print(f"The following features were used to generate potential URs: {prom_features}")
            return optimized_UR_probs, optimized_weights, SR_likelihood_dict, zero_disp_UR_probs, zero_disp_const_vals, zero_disp_SR_lik, violated_cons
        else:
            num_UR_disparities += 1
            print(f"Current URs did not yield high data likelihood. Continuing search with {num_UR_disparities}-disparity URs") 
            
            #create a list of realized SRs
            true_SRs = set(SR_likelihood_dict.keys())
            
            #calculate types of violations by markedness constraints
            for i in range(len(CONSTRAINTS)):
                if CONTYPE[i] == 'm':
                    con_feature = con_feats_dict[CONSTRAINTS[i]]
                    if optimized_weights[i] < 100:
                        for SR in true_SRs:
                            con_vios = vios(SR, '', SR)
                            if con_vios[i] > 0:
                                violated_cons.add(CONSTRAINTS[i])
                                prom_features.update(con_feature)
                                
    
optimized_UR_probs, optimized_weights, SR_lik_dict, zero_disp_UR_probs, zero_disp_const_vals, zero_disp_SR_lik, violated_cons = serial_disparity_search(initial_WEIGHTS, tagged_data)
for SR, log_lik in zero_disp_SR_lik.items():
    zero_disp_SR_lik[SR] = np.exp(log_lik)