###################################
# CLASS DEFINITION FOR OPTIMIZATION #
###################################
from __future__ import annotations

import os
import sys
import time
import numpy as np
import math
import copy
import traceback
import warnings
warnings.filterwarnings(
    'ignore',
    message=r"'torch\.jit\.script' is deprecated",
    category=FutureWarning,
)
import torch

from botorch.models import SingleTaskGP
from botorch.models.transforms.input import Normalize
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood
from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.optim import optimize_acqf

# Torch precision
dtype = torch.double

simDir = os.getcwd()
analysisDir = os.path.join(simDir, '..', 'Analysis')
sys.path.append(analysisDir)

from simulationClass import FIMS_Simulation
from runDataClass import runData

#**********************************************************************#
#**********************************************************************#
class FIMS_Optimizer:
    """
        
    Class representing the FIMS optimization algorithm.
    
    Note - Currently only accepts as inputs:
        hole radius, 
        pitch, 
        amplification distance (grid standoff height), 
        pad lengthand 
    """

#**********************************************************************#
    def __init__(self, params=None):
        """
        Initializes a FIMS_Optimization object.

        The input parameters should be a dictionary of lists.
        Each list must contain:
        - The minimum value for the parameter (float)
        - The maximum value for the parameter (float)
        
        Args:
            params (dict): Dictionary where keys are parameter names 
                           and values are lists of [Minimum, Maximum].
        """
        self.simFIMS = FIMS_Simulation()
        self._iterationLimit = 25
        self._precisionLimit = 0.5
        
        # Set geometry configuration and values
        self.params = params
        self._setupScalings()

        self.initialGeometry = {
            'padLength': 25.,
            'pitch': 55.,
            'amplificationGap': 30.,
            'gridThickness': 1.,
            'holeRadius': 16.,
            'driftLength': 200.,
            'thicknessSiO2': 5.,
            'pillarRadius': 5.,
        }
        self.curGeometry = copy.deepcopy(self.initialGeometry)

        self.geoConfig = self.simFIMS._geoConfiguration
        self._checkParameters()
        
        # Create log file for optimizer and save prior log file, if available.
        os.makedirs('log', exist_ok=True)
        self._statePath = 'log/optimizerState.pt'
        self._archivePriorRun()
        self._priorPoints = []
        self._priorFailed = []
        try:
            with open('log/logOptimizer.txt', 'w') as file:
                file.write('## FIMS Optimization Log ##\n')
        except OSError as e:
            raise FileNotFoundError(f'Unable to create log file: {e}') from e
        
        # Setup log file and timestamps
        self._optimizerLog = []
        self._startTime = time.perf_counter()

        # Maintain a record of previous trials and results
        self._lastRunParams = None
        self._lastRunResults = None

        return
                
#**********************************************************************#
    def __str__(self):
        """
        String containing all of the optimization parameters,
        along with their minimum and maximum values.
        """
        paramList = [f'{k}: {v}' for k, v in self.params.items()]
        paramString = ' '.join(paramList)
        return paramString

#**********************************************************************#
    def _checkParameters(self):
        """
        Checks the input parameters for correct format.
        """
        if self.params is None:
            raise ValueError('Error - No parameters provided.')
            
        allowedParams = [
            'holeRadius', 
            'amplificationGap', 
            'padLength', 
            'pitch',
            'fieldRatio'
        ]
        paramCopy = self.params.copy()

        for paramName, bounds in paramCopy.items():
            if paramName not in allowedParams:
                raise ValueError(f'Error: {paramName} not a valid parameter.')
            if not isinstance(bounds, list) or len(bounds) != 2:
                raise ValueError(f'Error: Invalid bounds {bounds}.')

        return 

#**********************************************************************#
    def _setInitialParameters(self, initialGuess={}):
        """
        initial value for each parameter. Dimensions in microns.
        
        args: 
            initialGuess (dict): dictionary of initial values to be used
            in the optimizer.
        """
        # Verify format
        if not isinstance(initialGuess, dict):
            raise ValueError('Error: Initial guess is not a dictionary')

        for param, value in initialGuess.items():
            if not isinstance(value, (int, float)):
                raise ValueError(f'Error: {param} value is not valid. Must be a number.')
            self.initialGeometry[param] = value
        
        return

#**********************************************************************#
    def setIterationLimit(self, iterLim):
        """
        Sets the optimization iteration limit.
        Defaults to 25.
        """
        setLimit = -1
        if isinstance(iterLim, (int, float)):
            setLimit = round(iterLim)

        self._iterationLimit = setLimit if setLimit >= 1 else 25
        return

#**********************************************************************#
    def setPrecisionLimit(self, geoLimit):
        """
        Sets the precision limit of geometry values.
        """
        self._precisionLimit = geoLimit
        return

#**********************************************************************#
    def _setupScalings(self):
        octagonFactor = 2 * math.cos(math.radians(67.5))

        self.holeShapeFactors = {
            'circle': (-2, -2),
            'hexagon': (-math.sqrt(3), -2),
            'octagon': (-2.0173, -octagonFactor),
            'triangle': (-2, -2),
            'kiki': (-math.sqrt(3), -2),
            'nesteggs': (-7.1, -7.1),
            'trivialpursuit': (-4.4, -4.4)
        }

        self.padShapeFactors = {
            'square': (-4 / math.sqrt(3), -1),
            'hexagon': (-math.sqrt(3), -2),
            'octagon': (-1.9601, -octagonFactor),
        }

        return
        
#**********************************************************************#
    def _getBoTorchConstraints(self, inputList):
        """
        Constructs BoTorch linear inequality constraints for unit cell geometries.
        
        Enforces:
            pitch >= hole
            pitch >= pad size
        """

        constraints = []

        #Buffer distance - TODO can restrict for pillars here
        buffer = 1 #1 um buffer

        #Get unit cell geometry
        hexCell = 'hexagon' in getattr(self.geoConfig, 'unitCell', 'hexagon')
        hexID = 0 if hexCell else 1

        holeShape = getattr(self.geoConfig, 'holeShape', 'circle')
        padShape = getattr(self.geoConfig, 'padShape', 'square')
        holeScale = -1.0 * self.holeShapeFactors.get(holeShape, (-2.0, -2.0))[hexID]
        padScale = -1.0 * self.padShapeFactors.get(padShape, (-2.0, -2.0))[hexID]

        hasPitch = 'pitch' in inputList
        hasHole = 'holeRadius' in inputList
        hasPad = 'padLength' in inputList

        pitchID = inputList.index('pitch') if hasPitch else -1
        holeID = inputList.index('holeRadius') if hasHole else -1
        padID = inputList.index('padLength') if hasPad else -1


        ##### Hole Size Constraint #####
        if hasPitch and hasHole: #Pitch and hole
            constraints.append((
                torch.tensor([pitchID, holeID], dtype=torch.long),
                torch.tensor([1.0, -holeScale], dtype=torch.double),
                buffer
            ))
        elif hasHole and not hasPitch: #fixed pitch
            pitch = self.initialGeometry['pitch']
            constraints.append((
                torch.tensor([holeID], dtype=torch.long),
                torch.tensor([-holeScale], dtype=torch.double),
                buffer - pitch
            ))
        elif hasPitch and not hasHole: #fixed hole
            holeRadius = self.initialGeometry['holeRadius']
            constraints.append((
                torch.tensor([pitchID], dtype=torch.long),
                torch.tensor([1.0], dtype=torch.double),
                holeScale*holeRadius + buffer
            ))


        ##### Pad Constraint #####
        if hasPitch and hasPad: #Pitch and pad
            constraints.append((
                torch.tensor([pitchID, padID], dtype=torch.long),
                torch.tensor([1.0, -padScale], dtype=torch.double),
                buffer
            ))
        elif hasPad and not hasPitch: #fixed pitch
            pitch = self.initialGeometry['pitch']
            constraints.append((
                    torch.tensor([padID], dtype=torch.long),
                    torch.tensor([-padScale], dtype=torch.double),
                    buffer - pitch
                ))
        elif hasPitch and not hasPad: #fixed pitch
            padLength = self.initialGeometry['padLength']
            constraints.append((
                torch.tensor([pitchID], dtype=torch.long),
                torch.tensor([1.0], dtype=torch.double),
                padScale*padLength + buffer
            ))


        return constraints if len(constraints) > 0 else None

#**********************************************************************#
    def _getIBN(self):
        """
        Runs a FIMS simulation and calculates
        the Ion Backflow Number (IBN) from the results.

        Returns:
            Average IBN and its standard error.
        """
        
        self.simFIMS.setGeometry(self.geoConfig)
        self.simFIMS.setParameters(self.curGeometry)
        runNumber = self.simFIMS.runForIBNOptimizer()
        
        # Get the IBN
        simData = runData(runNumber)
        IBN = simData.getCalcParameter('Average IBN')
        IBNError = simData.getCalcParameter('IBN Error')

        return IBN, IBNError

#**********************************************************************#
    def _IBNObjective(self, optimizerParam, inputList):
        """
        Objective function to optimize for minimum IBN.

        Updates the FIMS simulation with the given parameters, 
        runs the simulation, and returns the resulting IBN.

        Assumes that field ratio is not one of the input parameters.

        Note that optimizerParam and inputList must be in the same order.
        
        Args:
            optimizerParam (np.array): Flat array of parameters.
            inputList (list): List of parameter names (in order).
        
        Returns:
            resultIBN (float): The current IBN value.
            resultIBNError (flaot): The SEM of the IBN.
        """
        runStart = time.perf_counter()

        # Unpack and Upload the optimizer parameters
        paramDict = dict(zip(inputList, optimizerParam))
        self.curGeometry.update(paramDict)

        try:
            resultIBN, resultIBNError = self._getIBN()
            resultIBN, resultIBNError = float(resultIBN), float(resultIBNError)
            if not (math.isfinite(resultIBN) and math.isfinite(resultIBNError)):
                raise ValueError(f'non-finite result {resultIBN} +/- {resultIBNError}')
        except Exception as e:
            print(f'\tSimulation failed for params {paramDict}: {e}')
            resultIBN, resultIBNError = None, None
        
        # Get time stamps
        runEnd = time.perf_counter()
        runTime = runEnd - runStart
        totalTime = runEnd - self._startTime
        
        # Update the optimizer log
        self._optimizerLog.append({
            'params': paramDict,
            'IBN': resultIBN, 
            'IBNError': resultIBNError
        })

        with open('log/logOptimizer.txt', 'a') as file:
                file.write(f'\nIteration {len(self._optimizerLog)}\n')
                for param, value in paramDict.items():
                    file.write(f'\t{param}: {value}\n')
                file.write(f'\tIBN: {resultIBN}\n')
                file.write(f'\tIBNError: {resultIBNError}\n')
                file.write(f'Run Time: {runTime}\n')
                file.write(f'Total Time: {totalTime}')
                
        # Print the current IBN value for this iteration
        if resultIBN is None:
            print(f'\tIteration {len(self._optimizerLog)}: simulation FAILED\n')
        else:
            print(f'\tIteration {len(self._optimizerLog)}: IBN = {resultIBN:.6f} +/- {resultIBNError:.6f}\n')
        print(f'\n{"*"*72}\n')
        
        return resultIBN, resultIBNError

#**********************************************************************#

    def setGeometry(self, geometry):
        """
        Sets the shape of the geometry.
         
        args:
            geoConfig (dataClass: parameters defining the geometry to be generated.
                unitCell: shape of the unit cell.
                padShape: shape of the readout pad.
                holeShape: shape of the grid holes.
                scaleOption: scale of the geometry generated.
        """
        
        self.geoConfig = geometry

        return

#**********************************************************************#

    def _snapToPrecision(self, geoValues):
        """
        Round geometry values to the nearest step size
        """
        stepSize = self._precisionLimit
        roundedValues = np.round(geoValues/stepSize)*stepSize
        return roundedValues
        
#**********************************************************************#

    def _checkConstraintsMet(self, candidate, constraints):
        """Verifies if a snapped candidate still meets BoTorch linear constraints."""
        if constraints is None:
            return True
        candTensor = torch.tensor(candidate, dtype=dtype)
        for indices, coefficients, rhs in constraints:
            # BoTorch constraint format: sum(coefficients * x[indices]) >= rhs
            if torch.sum(coefficients * candTensor[indices]) < rhs:
                return False
        return True

#**********************************************************************#

    def _archivePriorRun(self):
        """
        Archives previous optimizer run's log and state files.
        
        Files are archived at ../Data/optimizerArchive
        """
        self._archiveDir = os.path.join('../', 'Data', 'optimizerArchive')
        self._archivedFiles = {'log': None, 'state': None}

        for key, path in [('log', 'log/logOptimizer.txt'), ('state', self._statePath)]:
            if not os.path.exists(path):
                continue

            # A log with no iterations is overwritten.
            if key == 'log':
                with open(path, 'r') as file:
                    if not any(line.startswith('Iteration ') for line in file):
                        continue

            # Stamp with the time the previous run last wrote the file
            stamp = time.strftime('%Y%m%d_%H%M%S', time.localtime(os.path.getmtime(path)))
            os.makedirs(self._archiveDir, exist_ok=True)
            newPath = os.path.join(self._archiveDir, f'{stamp}_{os.path.basename(path)}')
            count = 1
            while os.path.exists(newPath):
                newPath = os.path.join(self._archiveDir, f'{stamp}_{count}_{os.path.basename(path)}')
                count += 1

            os.replace(path, newPath)
            self._archivedFiles[key] = newPath
            print(f'\tArchived previous optimizer file: {newPath}')

        return

#**********************************************************************#

    def _geoConfigDict(self):
        """Configure geometry as strings for torch.load."""
        out = {}
        for field in ['unitCell', 'holeShape', 'padShape', 'scale']:
            value = getattr(self.geoConfig, field, None)
            out[field] = str(getattr(value, 'value', value))
        
        return out

#**********************************************************************#

    def _saveState(self, inputList, X, negIBN, IBNVar, failedPoints):
        """
        Saves optimizer data to a temporary file in case of interruption.
        
        Saved to log/optimizerState.pt.
        """
        numInput = len(inputList)
        pointArray = np.asarray(X, dtype=float).reshape(-1, numInput)
        state = {
            'version': 2,
            'inputList': list(inputList),
            'points': pointArray.tolist(),
            'IBN': (-np.asarray(negIBN, dtype=float).reshape(-1)).tolist(),
            'IBNError': np.sqrt(np.asarray(IBNVar, dtype=float).reshape(-1)).tolist(),
            'failedPoints': np.asarray(failedPoints, dtype=float).reshape(-1, numInput).tolist(),
            'fixedGeometry': {key: float(val) for key, val in self.initialGeometry.items() if key not in inputList},
            'geoConfig': self._geoConfigDict(),
            'precision': float(self._precisionLimit),
            'numSimulations': len(self._optimizerLog),
            'saved': time.strftime('%Y-%m-%d %H:%M:%S'),
        }
        tmpPath = self._statePath + '.tmp'
        torch.save(state, tmpPath)
        os.replace(tmpPath, self._statePath)
        
        return

#**********************************************************************#

    def _readStateFile(self, path):
        """Reads an optimizerState.pt file."""
        
        state = torch.load(path, weights_only=True)
        points, failed = [], []

        if state.get('version', 1) >= 2:
            names = state['inputList']
            for pnt, ibn, err in zip(state['points'], state['IBN'], state['IBNError']):
                points.append((dict(zip(names, pnt)), ibn, err))
            failed = [dict(zip(names, fPnt)) for fPnt in state['failedPoints']]

            # Refuse data from a different fixed geometry or different shapes
            for key, value in state.get('fixedGeometry', {}).items():
                if key not in self.params and not math.isclose(value, float(self.initialGeometry.get(key, math.nan))):
                    raise ValueError(
                        f'{path}: prior run used {key} = {value}, current value is '
                        f'{self.initialGeometry.get(key)}. Data is not comparable.'
                    )
            if state.get('geoConfig') and state['geoConfig'] != self._geoConfigDict():
                raise ValueError(
                    f'{path}: prior geometry config {state["geoConfig"]} differs from '
                    f'current {self._geoConfigDict()}. Data is not comparable.'
                )
        else:
            # Original format: tensors only, no parameter names saved.
            names = list(self.params.keys())
            print(f'Warning: {path} has no parameter names; assuming order {names}')
            inValList = state['inValues'].tolist()
            ibns = (-state['inResults']).reshape(-1).tolist()
            errs = state['inResultsVar'].sqrt().reshape(-1).tolist()
            for inputVal, ibn, err in zip(inValList, ibns, errs):
                points.append((dict(zip(names, inputVal)), ibn, err))

        return points, failed

#**********************************************************************#

    def _readLogFile(self, path):
        """Reads a logOptimizer.txt file."""
        points, failed = [], []
        entry = None

        def flush(entry):
            if entry is None or 'IBN' not in entry or 'IBNError' not in entry:
                return  # no entry or incomplete block
            if entry['IBN'] is None or entry['IBNError'] is None:
                failed.append(entry['params'])
            else:
                points.append((entry['params'], entry['IBN'], entry['IBNError']))

        with open(path, 'r') as file:
            for line in file:
                text = line.strip()
                if text.startswith('Iteration '):
                    flush(entry)
                    entry = {'params': {}}
                elif text.startswith('##'):
                    # Header or final block text
                    flush(entry)
                    entry = None
                elif entry is not None and line.startswith('\t') and ':' in text:
                    key, value = (part.strip() for part in text.split(':', 1))
                    try:
                        number = None if value == 'None' else float(value)
                    except ValueError:
                        continue
                    if key in ('IBN', 'IBNError'):
                        entry[key] = number
                    elif number is not None:
                        entry['params'][key] = number
        flush(entry)

        return points, failed

#**********************************************************************#

    def _findLatestState(self):
        """Finds the state file of the most recent run."""
        if self._archivedFiles['state'] is not None:
            return self._archivedFiles['state']

        if not os.path.isdir(self._archiveDir):
            return None
        stateFiles = [
            os.path.join(self._archiveDir, name)
            for name in os.listdir(self._archiveDir)
            if name.endswith('optimizerState.pt')
        ]
        if not stateFiles:
            return None
        
        return max(stateFiles, key=os.path.getmtime)

#**********************************************************************#

    def loadPriorData(self, path=None):
        """
        Loads results from a prior optimizer run.

        Must be called before the optimizer. Can be called more than once
        to combine multiple runs.
        
        Args: 
            path (str): file path of prior data.
        """
        if path is None:
            path = self._findLatestState()
            if path is None:
                print('Warning: no prior optimizer run found. Starting fresh.')
                return

        if not os.path.exists(path):
            raise FileNotFoundError(f'Prior optimizer data not found: {path}')

        if path.endswith('.pt'):
            points, failed = self._readStateFile(path)
        else:
            points, failed = self._readLogFile(path)

        self._priorPoints.extend(points)
        self._priorFailed.extend(failed)
        print(f'\tLoaded {len(points)} successful and {len(failed)} failed prior points from {path}')
        
        return

#**********************************************************************#

    def _priorAsArrays(self, inputList, minBounds, maxBounds, constraints):
        """
        Converts loaded data to arrays in inputList order. 
        
        Drops points that are missing a parameter, used a different value
        for a fixed parameter (even if the parameter wasn't fixed in the 
        prior run), violate the current constraints, or are duplicates.
        """
        def toArray(params):
            if any(name not in params for name in inputList):
                return None
            for name, value in params.items():
                if name not in inputList and name in self.initialGeometry:
                    if not math.isclose(value, float(self.initialGeometry[name])):
                        return None
            values = self._snapToPrecision(np.array([float(params[n]) for n in inputList]))
            if np.any(values < np.array(minBounds)) or np.any(values > np.array(maxBounds)):
                return None
            if not self._checkConstraintsMet(values, constraints):
                return None
            return values

        good, IBNs, errs, failed = [], [], [], []
        dropped = 0
        for params, ibn, err in self._priorPoints:
            paramArray = toArray(params)
            if paramArray is None or not (math.isfinite(ibn) and math.isfinite(err)):
                dropped += 1
                continue
            if any(np.allclose(paramArray, gParam) for gParam in good):
                continue
            good.append(paramArray)
            IBNs.append(ibn)
            errs.append(err)
        for params in self._priorFailed:
            paramArray = toArray(params)
            if paramArray is not None and not any(np.allclose(paramArray, fParam) for fParam in failed):
                failed.append(paramArray)

        if dropped:
            print(f'Warning: {dropped} prior points did not match the current setup and were not used.')
        print(f'\tUsing {len(good)} prior points ({len(failed)} prior failures also recorded).')
        
        return good, IBNs, errs, failed

#**********************************************************************#

    def optimizeForIBN(self, initialGuess={}):
        """
        Runs an optimization routine to find the FIMS parameters that 
        minimize the Ion Backflow Number (IBN).

        Uses Bayesian optimization via BoTorch.
        
        Args:
            initialGuess (dict): dictionary of initial optimizer values
        
        Returns:
            dict: A dictionary containing:
                - params (dict): Optimal FIMS parameters.
                - IBNValue (float): Final minimum IBN value.
                - IBNError (float): Error of IBN.
                - success (bool): Success status of minimization.
        """
        # Unpack optimizer parameters and bounds
        inputList = list(self.params.keys())
        minBounds = [self.params[name][0] for name in inputList]
        maxBounds = [self.params[name][1] for name in inputList]
        
        # Verify and set the initial guess
        self._setInitialParameters(initialGuess)
        self.simFIMS.setParameters(self.initialGeometry)
        
        # Set the constraints
        lower = torch.tensor(minBounds, dtype=dtype)
        upper = torch.tensor(maxBounds, dtype=dtype)
        boundsTensor = torch.stack([lower, upper])
        inequalityConstraints = self._getBoTorchConstraints(inputList)

        print(f'{"*"*20} Beginning BoTorch optimization {"*"*20}')

        # Get data from previous runs
        priorGood, priorIBN, priorErr, failedPoints = self._priorAsArrays(
            inputList, minBounds, maxBounds, inequalityConstraints
        )
        goodPoints = list(priorGood)
        IBNList = [[-val] for val in priorIBN] #BoTorch tries to maximize, so invert
        IBNVarList = [[err**2] for err in priorErr]

        def isKnown(inp):
            return (any(np.allclose(inp, gPnt) for gPnt in goodPoints)
                    or any(np.allclose(inp, fPnt) for fPnt in failedPoints))

        # Initial Design
        numInit = max(5, len(inputList)*3)
        numNew = max(0, numInit - len(goodPoints))
        initPoints = []

        # Validate and evaluate the initial guess
        guess = self._snapToPrecision(np.array([float(self.initialGeometry[n]) for n in inputList]))
        if (np.all(guess >= np.array(minBounds)) and np.all(guess <= np.array(maxBounds))
                and self._checkConstraintsMet(guess, inequalityConstraints)):
            if numNew > 0 and not isKnown(guess):
                initPoints.append(guess)
        else:
            print(f'Warning: initial guess {dict(zip(inputList, guess))} is infeasible. Skipping it.')
        
        # Get new points after initial guess
        attempts = 0
        while len(initPoints) < numNew and attempts < 100000:
            attempts += 1
            raw = lower + (upper - lower) * torch.rand(len(inputList), dtype=dtype)
            cand = self._snapToPrecision(raw.numpy())
            if not self._checkConstraintsMet(cand, inequalityConstraints):
                continue
            if any(np.allclose(cand, p) for p in initPoints) or isKnown(cand):
                continue
            initPoints.append(cand)

        # Save prior data to new state file
        self._saveState(inputList, goodPoints, IBNList, IBNVarList, failedPoints)

        for point in initPoints:
            valueIBN, errorIBN = self._IBNObjective(point, inputList)
            if valueIBN is None:
                failedPoints.append(point)
            else:
                goodPoints.append(point)
                IBNList.append([-valueIBN]) #BoTorch tries to maximize, so invert
                IBNVarList.append([errorIBN**2])
            self._saveState(inputList, goodPoints, IBNList, IBNVarList, failedPoints)

        if len(goodPoints) < 2:
            raise RuntimeError(
                f'Only {len(goodPoints)} successful points ({len(priorGood)} prior, '
                f'{len(initPoints)} new simulations attempted); '
                'cannot fit a GP. Check log/logOptimizer.txt and the simulation output.'
            )

        inValues = torch.tensor(np.array(goodPoints), dtype=dtype)
        inResults = torch.tensor(IBNList, dtype=dtype)
        inResultsVar = torch.tensor(IBNVarList, dtype=dtype)
        
        finalParams = self.initialGeometry
        finalIBN = None
        finalIBNErr = None
        finalStatus = False

        try:
            # Optimization steps
            for inIter in range(self._iterationLimit):
                gp = SingleTaskGP(
                    inValues, 
                    inResults, 
                    train_Yvar=inResultsVar,
                    input_transform=Normalize(d=len(inputList), bounds=boundsTensor),
                )
                mll = ExactMarginalLogLikelihood(gp.likelihood, gp)
                fit_gpytorch_mll(mll)

                aqcFunction = qLogNoisyExpectedImprovement(
                    model=gp,
                    X_baseline=inValues,
                    prune_baseline=True
                )

                # Get a batch of 5 candidates in case the best one is a duplicate or invalid after snapping
                candidateContinuous, _ = optimize_acqf(
                    acq_function=aqcFunction,
                    bounds=boundsTensor,
                    inequality_constraints=inequalityConstraints,
                    q=5,
                    num_restarts=10,
                    raw_samples=512,
                )

                validCandidate = None
                for cand in candidateContinuous:
                    snapCand = self._snapToPrecision(cand.detach().cpu().numpy())
                    
                    # Check if already evaluated this exact point
                    isDuplicate = any(np.allclose(snapCand, v.numpy()) for v in inValues)
                    isDuplicate = isDuplicate or any(np.allclose(snapCand, f) for f in failedPoints)
                    
                    if isDuplicate:
                        continue  
                    # Check if snapping broke the constraints
                    if not self._checkConstraintsMet(snapCand, inequalityConstraints):
                        continue
                        
                    validCandidate = snapCand
                    break
                
                if validCandidate is None:
                    print('Warning: Could not find unique/valid candidate. Ending optimization early.')
                    break # Exhausted the grid precision at this optimum

                #Get new IBN values
                newIBN, newIBNErr = self._IBNObjective(validCandidate, inputList)

                # Save run data
                if newIBN is None or newIBNErr is None:
                    print(f"\tSkipping failed candidate: {validCandidate}")
                    failedPoints.append(validCandidate)
                    self._saveState(inputList, inValues, inResults, inResultsVar, failedPoints)
                    continue

                # Append grid tensor back into dataset
                candidateTensor = torch.tensor(validCandidate, dtype=dtype).unsqueeze(0)
                inValues = torch.cat([inValues, candidateTensor], dim=0)
                inResults = torch.cat([inResults, torch.tensor([[-newIBN]], dtype=dtype)], dim=0) #BoTorch tries to maximize, so invert
                inResultsVar = torch.cat([inResultsVar, torch.tensor([[newIBNErr**2]], dtype=dtype)], dim=0)

                self._saveState(inputList, inValues, inResults, inResultsVar, failedPoints)

            finalStatus = True

        except Exception as e:
            print(f'\tBoTorch optimization failed: {e}')
            traceback.print_exc()
            finalStatus = False
        
        # Report the best point
        bestIDx = torch.argmax(inResults)
        finalParams = dict(zip(inputList, inValues[bestIDx].tolist()))
        finalIBN = -inResults[bestIDx].item()
        finalIBNErr = math.sqrt(inResultsVar[bestIDx].item())
        
        
        print(f'\n{"*"*25} Optimization Complete {"*"*24}')
        fullFinalParams = self.initialGeometry.copy()
        fullFinalParams.update(finalParams)
        self.simFIMS.setParameters(fullFinalParams)
        
        resultVals = {
            'params': self.simFIMS.getAllParam(),
            'IBNValue': finalIBN,
            'IBNError': finalIBNErr,
            'success': finalStatus,
        }
        
        print(f"Optimal IBN value = {resultVals['IBNValue']} +/- {resultVals['IBNError']}")
        print('Optimal Parameter Values:')
        print(self.simFIMS)
        
        # Final log statement to verify optimizer ran to completion
        totalTime = time.perf_counter() - self._startTime
        with open('log/logOptimizer.txt', 'a') as file:
            file.write('\n\n## OPTIMIZATION COMPLETE ##\n')
            file.write(f'\tFinished: {time.strftime("%Y-%m-%d %H:%M:%S")}\n')
            file.write(f'\tSimulations run: {len(self._optimizerLog)}\n')
            file.write(f'\tSuccess Status: {finalStatus}\n')
            for param, value in finalParams.items():
                file.write(f'\t{param}: {value}\n')
            file.write(f'\tBest IBN: {finalIBN} +/- {finalIBNErr}\n')
            file.write(f'Total Time: {totalTime}\n')
        
        return resultVals
    
