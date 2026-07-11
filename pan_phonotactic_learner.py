#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Tue Dec 30 11:08:29 2025

@author: joncparamore
"""
# %% import packages
import os
from math import exp, log
import numpy as np
import pandas as pd
import scipy.optimize
from pathlib import Path
import csv
# %% import data
os.chdir("/Users/joncparamore/Github/UR_PHaSE_Learner") 
#Set directory to appropriate location
# Directory containing this Python file
try:
    SCRIPT_DIR = Path(__file__).resolve().parent
except NameError:
    # Fallback for notebooks / interactive sessions
    SCRIPT_DIR = Path.cwd()
#import surface forms from csv
with open(SCRIPT_DIR/"pan_data.csv", "r", encoding="utf-8-sig", newline = "") as file:
    reader = csv.reader(file)
    surface_forms = [row[0].strip() for row in reader if row]
del file, reader, SCRIPT_DIR
# %% pull in ipa features chart. This chart is a csv that shows what each ipa symbol maps to in the current code.
#Because working with standard ipa symbols that are represented with more than one unicode symbol makes things complex,
#the ipa_segs csv has a column showing the ipa symbol and a second column (code_symbol) that shows how that ipa symbol
#is represented in the current code and Punjabi data csv.
ipa_segs = pd.read_csv('IPA_segment_feature_vals.csv')
##define sets of segments that can be referred to quickly by constraints
#set of nasal vowels
NASALV = ipa_segs.loc[(ipa_segs['nasal'] == '+') & (ipa_segs['syllabic'] == '+'), 'code_symbol'].tolist()
#set of oral vowels
ORALV = ipa_segs.loc[(ipa_segs['nasal'] == '-') & (ipa_segs['syllabic'] == '+'), 'code_symbol'].tolist()
#set of oral glides
ORALG =  ipa_segs.loc[(ipa_segs['nasal'] == '-') & (ipa_segs['syllabic'] == '-') & (ipa_segs['vocalic'] == '+'), 'code_symbol'].tolist()
#set of nasal glides
NASALG = ipa_segs.loc[(ipa_segs['nasal'] == '+') & (ipa_segs['syllabic'] == '-') & (ipa_segs['vocalic'] == '+'), 'code_symbol'].tolist()
#set of oral obstruents
ORALOBS = ipa_segs.loc[(ipa_segs['nasal'] == '-') & (ipa_segs['sonorant'] == '-'), 'code_symbol'].tolist()
#set of nasal obstruents
NASALOBS= ipa_segs.loc[(ipa_segs['nasal'] == '+') & (ipa_segs['sonorant'] == '-'), 'code_symbol'].tolist()
OBS = ORALOBS + NASALOBS
#set of nasal laterals
NASALLAT= ipa_segs.loc[(ipa_segs['nasal'] == '+') & (ipa_segs['lateral'] == '+'), 'code_symbol'].tolist()
#Defining nasal consonants
NASALC = ipa_segs.loc[(ipa_segs['nasal'] == '+') & (ipa_segs['vocalic'] == '-') & (ipa_segs['sonorant'] == '+') & (ipa_segs['lateral'] == '-'), 'code_symbol'].tolist()
#list of all nasal segments
NASAL = NASALV + NASALG + NASALOBS + NASALC
#set of low and round vowels
LowRdV = ipa_segs.loc[(ipa_segs['syllabic'] == '+') & (ipa_segs['round'] == '+') & (ipa_segs['low'] == '+'), 'code_symbol'].tolist()

# %% Constraints and Definitions
#List of the names of the constraints used in this simulation
CONSTRAINTS = "Sprd-L *NasObs *NasLat *NasG *NasV *VN *LowRdV".split()
#setting all constraint weights to 50
initial_WEIGHTS = [50] * len(CONSTRAINTS)

####Constraint Violations definitions
#Function that determines violations for each word for all constraints in model
#inputs are words in surface_forms list
#output is a list of violations for the markedness constraints..e.g., [1, 2, 0, 0, etc.]
def vios(word):
    #create list to track violations
    violations = []
    
    ####Sprd-L
    #For every occurrence of a (+nas) feature in a prosodic word, if that (+nas) feature is dominated by some segment, 
    #assign a violation for every segment to the left of that segment in the prosodic word that does not dominate the (+nas) feature.
    #define variable to hold number of violations
    SprdL = 0
    counted_non_nasal_segments = set() #makes sure each segment to the left of one or more nasals is only counted once as violation
    #iterate over every
    #iterate over every segment in the UR
    for seg in range(len(word)):
        current_seg = word[seg] #defining what the current segment is
        #Check if the current segment is NASAL
        if current_seg in NASAL:
            #For each segment to the left of the current nasal segment
            for j in range(seg-1, -1, -1):
                left_seg = word[j]
                # If an obstruent is encountered, 
                if (left_seg in OBS):
                    #if it is oral and hasn't been counted, count it and stop
                    if (left_seg not in NASAL) and (j not in counted_non_nasal_segments):
                        counted_non_nasal_segments.add(j)
                        SprdL += 1  # Count the obstruent as a violation
                        break
                    #if it is oral and HAS been counted, just stop
                    elif (left_seg not in NASAL) and (j in counted_non_nasal_segments):
                        break
                    #if the obstruent is nasal, just stop
                    elif (left_seg in NASAL):
                        break
                elif (left_seg not in NASAL) and (j not in counted_non_nasal_segments):
                    # Add the left segment to the set if it hasn't been counted
                    counted_non_nasal_segments.add(j)
                    SprdL += 1           
                    
    #append number of violations of Sprd-L to the violation vector, violations
    violations.append(SprdL)
    
    ####*NasObs
    #Assign a violation for every obstruent that is nasal.     
    #define variable to hold number of violations
    StarNasObs = 0
    #iterate over every segment in the word
    for seg in range(len(word)):
        current_seg = word[seg]
        if current_seg in NASALOBS:
            StarNasObs += 1
    #append number of violations of StarNasObs to the violation vector, violations
    violations.append(StarNasObs)
    
    ####*NasLat
    #Assign a violation for every obstruent that is nasal.     
    #define variable to hold number of violations
    StarNasLat = 0
    #iterate over every segment in the word
    for seg in range(len(word)):
        current_seg = word[seg]
        if current_seg in NASALLAT:
            StarNasLat += 1
    #append number of violations of StarNasLat to the violation vector, violations
    violations.append(StarNasLat)
    
    ####*NasG
    #Assign a violation for every glide that is nasal.      
    #define variable to hold number of violations
    StarNasG = 0
    #iterate over every segment in the word
    for seg in range(len(word)):
        current_seg = word[seg]
        if current_seg in NASALG:
            StarNasG += 1
    #append number of violations of StarNasG to the violation vector, violations
    violations.append(StarNasG)
    
    ####*NasV
    ##Assign a violation for every nasal vowel.
    #define variable to hold number of violations
    StarNasV = 0
    #iterate over every segment in the SR
    for seg in range(len(word)):
        current_seg = word[seg]
        if current_seg in NASALV:
            StarNasV += 1
    #append number of violations of StarNasV to the violation vector, violations
    violations.append(StarNasV)
    
    ####*VN
    #Assign a violation for every oral vowel that occurs before a nasal consonant
    #define variable to hold number of violations
    StarVN = 0
    #iterate over every segment in the word
    for seg in range(1, len(word)):
        if word[seg-1] in ORALV and word[seg] in NASALC:
            StarVN += 1
    #append number of violations of *VN to the violation vector, violations
    violations.append(StarVN)
    
    ####*LowRdV
    ##Assign a violation for every low round vowel that appears on the surface.
    #define variable to hold number of violations
    StarLowRdV = 0
    #iterate over every segment in the SR
    for seg in range(len(word)):
        current_seg = word[seg]
        if current_seg in LowRdV:
            StarLowRdV += 1
    #append number of violations of StarLowRdV to the violation vector, violations
    violations.append(StarLowRdV)
    
    return violations

# %% L2 Gaussian Prior
#Defining relevant constants for the prior
#numcon represents the number of constraints in the grammar.
numcon=len(CONSTRAINTS)
#SIGMAM is a constant that represents the plasticity of markedness constraints, the higher SIGMAM, the more markedness constraints can move.
SIGMAM=10
#mbias is the constraint weight that markedness constraints are biased towards---meant to be high, in order to encourage grammar restrictiveness
mbias=100
#Bound used to prevent constraint weights from getting below zero.
negative=-0.00000001

#Prior function
#input is the inital WEIGHTS
#output is prior value
#Calculate the L2 gaussian prior, the sum of the difference of each weight from it's bias point (mbias) squared divided by the associated SIGMA value
def prior(WEIGHTS):
    total=0
    for i in range(len(WEIGHTS)):
        w = WEIGHTS[i]
        total += (w - mbias)**2 / (2 * SIGMAM**2)
    return total	

# %% Calculating Harmony scores and MaxEnt Probabilities
####Harmony Score Generator
#inputs are word to determine violations and Constraint WEIGHTS 
#output is a harmony score value for the word
def harmony(word, WEIGHTS):
    #set the base harmony score at zero
    harmonyscore = 0
    #find the violation vector of the current word
    violations = vios(word)
    #Perform dot product of the constraint weight and violation vectors
    for x in range(len(violations)):
        harmonyscore += WEIGHTS[x] * (-violations[x])
    #return harmony score
    return harmonyscore

####probability generator
#inputs are word and initital WEIGHTS. 
#harmony() function called to provide harmony scores for each candidate.
#output is dictionary with each word as a key and the associated P(x) as the value.
def probs(words, WEIGHTS):
    
    #initialize total harmony score
    MaxEntTotal=0
    
    #initialize dictionary to store harmony score for each word
    MaxEntDict={}
    
	#For each word find the MaxEnt Value and add it to the total MaxEnt score of all words.
    for word in words:
        MaxEntDict[word] = exp(harmony(word, WEIGHTS))
        MaxEntTotal += MaxEntDict[word]
    
    #Calculate the probability for each word
    for word in MaxEntDict: 
        if MaxEntTotal < 1e-150: #If all forms have very low probability give all 0 probability
            MaxEntDict[word]=0
        else:
            MaxEntDict[word] = MaxEntDict[word] / MaxEntTotal #calculate MaxEnt P(x)
    
    return MaxEntDict


# %% Objective Function
#input is a vector of initialWEIGHTS
#probs() function called in Objective
#prior is called in Objective
#output is the value of the objective: the negative log likelihood of the data (objective_value) + prior value
def objective(parameters):
    #Define constraint weights as w
    w = parameters
    
    #initialize variable to store sum of all negative log likelihood values for all data points
    objective_value = 0
    
    #initialize empty dictionary to store calculated probabilities for each word
    wordprobs = {}
    #variable that stores the output of the probs() function to calculate probabilities of words, given current weights (w)
    wordprobs = probs(surface_forms, w)
            
    for word in wordprobs:
        #extract the likelihood of each observed word from wordprobs
        likelihood = wordprobs[word]
        
        #if likelihood of the winner is super low, print error to mess up the objective function
        if likelihood <= 1e-150:
            objective_value += float('inf')
        #otherwise, add the negative log likelihood of the word to objective_value
        else:
            objective_value += -log(likelihood)
            
    #As a failsafe, if some parameter is outside of its bounds, make the objective really big to let the algorithm know it messed up
    for x in parameters:
        if x < negative:
            return float('inf')
    
    #return the sum of the negative log likelihood with the prior on constraints
    return objective_value + prior(w) 

# %% Gradient Descent
#Function to calculate the gradient of the objective function
#input is initialWEIGHTS
#vios() called
#probs() called
#output is the gradient (slope of error at objective function value)
def gradient(parameters):
    #Initialize an empty list to store the gradients for each weight
    grad = []
    #assign parameters input to WEIGHTS
    WEIGHTS = parameters
    
    #initialize lists to store the observed 'Observed' and expected 'Expected' violation counts for each constraint: zeros as initial violations
    Observed = [0] * len(WEIGHTS)
    Expected = [0] * len(WEIGHTS)

    #iterate over each word in surface_forms, calculating observed violations
    for word in surface_forms:
        #Call vios() function to calculate observed violations for the current word
        violations = vios(word)
        
        #add the violations for the current word to the 'Observed' list
        for x in range(len(violations)):
            Observed[x] += violations[x]
    
    #now iterate over each word in surface_forms again, calculating 'Expected' violations, given the current constraint weights
    #determine the probabilities of each word under current parameters
    probdist = probs(surface_forms, WEIGHTS)
    #define the number of words in the dataset
    N = len(surface_forms)
    #iterate over each word/probability pair in probdist
    for word, p in probdist.items():
        #calculate expected violations for each constraint
        violations = vios(word)
        for i in range(len(violations)):
                Expected[i] += (N*p) * violations[i]
    
    #iterate over observed and expected violations and calculate the gradient for each weight
    for x in range(len(Observed)):
        grad.append((Observed[x] - Expected[x] + (WEIGHTS[x] - mbias) / (SIGMAM**2)))
    
    #print out current constraint weights for inspection
    print("---CONSTRAINTS------")
    printconstraints(parameters)
    
    #Calculate magnitude of the gradient vector, showing how large the gradient is overall
    print(f" gradient {np.linalg.norm(grad)}")
    
    #Print current value of objective function
    print(f" objective  {objective(parameters)}")
    
    #print full gradient vector
    print(grad)
    
    #convert the gradient list to a NumPy array for use in optimization algorithm
    return np.asarray(grad)

#function to print constraint weights
#Print the weight of each constraint, with its name.
def printconstraints(constraints):
    string = ""
    for x in range(numcon):
        string += f"\t{CONSTRAINTS[x]}\t{constraints[x]:.2f},"
        if x % 4 == 3:
            print(string)
            string = ""
    if string:
        print(string)
        
# %% Optimization Function
#Create bounds for the optimization algorithm (don't let constraints or frequencies get negative or weights get above 100)
wbound=(0,100)
bounds=[wbound,]*(numcon)

####SLSQP optimization algorithm
#inputs are (1) the objective function, (2) array of initialWEIGHTS, (3) bounds of initialWEIGHTS, (4) gradient() function, eps (stepsize), etc.
#output is a summary of the optimization.
#Run the SLSQP optimization algorithm on the objective function using the gradient function as a jacobian.
res=scipy.optimize.minimize(objective,#efines my objective function as the function I want to minimize
                            np.asarray(initial_WEIGHTS), #converts initial WEIGHTS to a NumPy array for optimization starting point
                            method='SLSQP', #Specifies that SLSQP algorithm should be used
                            bounds=bounds, #applies previously-defined bounds to set limits on constraint weights
                            jac=gradient, #Specifies above gradient function as the Jacobian, allowing optimizer to use the gradient to find the direction of steepest descent
                            options={'maxiter':1000, #limit the maximum number of iterations to 1000
                                     'ftol':1e-10, #Sets the function tolerance to 1e-50, meaning the optimizer will stop when changes in the function value are smaller than this threshold.
                                     'eps':1e-5, #sets step size of the Jacobian (step_size = gradient * Learning_Rate)
                                     'disp': True #display convergence message once optimization is complete
                                     })

####post-optimization printing

#stores optimized weights and prints them
w1=res.x 
print("------Optimized Constraint Weights------")
print(w1)


#Print the results of the simulation.
print("CONSTRAINT WEIGHTINGS:")
for x in range(len(w1)):
	print (f"{CONSTRAINTS[x]}\t\t{w1[x]:.2f}")
    
phonotactic_constraints = np.round(w1, 2)
print(phonotactic_constraints)