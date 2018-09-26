package org.openmarkov.inference.dlimidevaluation;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.openmarkov.core.exception.NodeNotFoundException;
import org.openmarkov.core.exception.NonProjectablePotentialException;
import org.openmarkov.core.exception.WrongCriterionException;
import org.openmarkov.core.model.network.*;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.PotentialRole;
import org.openmarkov.core.model.network.potential.TablePotential;
import org.openmarkov.core.model.network.potential.operation.AuxiliaryOperations;
import org.openmarkov.core.model.network.potential.operation.DiscretePotentialOperations;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;

public class StrategySpectrum {

    public List<List<Node>> getOrderedNodesBySlice() {
        return orderedNodesBySlice;
    }

    private List<List<Node>> orderedNodesBySlice;

    // The next three lists has the same length.
    private List<Node> decisionNodes; // This holds the node
    private int[] nStates;            // This its number of states
    private int[] nParentConfigs;    // This its number of parent configurations

    private int horizon;



    private int[] values;
    private int[] maximumValues;     // Maximum value for each element

    private Logger logger;


    /** Constructs a random strategy for the net **/
    public StrategySpectrum(ProbNet probNet, int horizon) {

        this.logger = LogManager.getLogger(StrategySpectrum.class.getName());


        this.horizon = horizon;
        orderedNodesBySlice = orderNodesBySlice(probNet);

        // Separate the decision nodes
        decisionNodes = new ArrayList<>();
        for (List<Node> slice : orderedNodesBySlice) {
            for (Node node : slice) {
                if (node.getNodeType() == NodeType.DECISION) {
                    decisionNodes.add(node);
                }
            }
        }

        // As parallel arrays, get the number of parent configs and number of states for each decision node
        nStates = new int[decisionNodes.size()];
        nParentConfigs = new int[decisionNodes.size()];
        for (int d = 0; d < decisionNodes.size(); d++) {

            int nParentConfigs = 1;
            for (Node parent : decisionNodes.get(d).getParents()) {
                nParentConfigs *= parent.getVariable().getNumStates();
            }
            this.nParentConfigs[d] = nParentConfigs;
            nStates[d] = decisionNodes.get(d).getVariable().getNumStates();
        }

        // Compute the size of the strategy in its compressed form
        int valuesSize = 0;
        for (int d = 0; d < decisionNodes.size(); d++) {
            valuesSize += nParentConfigs[d];
        }

        this.values = new int[valuesSize];
        maximumValues = new int[valuesSize];

        // Generate the random values
        int v = 0;
        for (int d = 0; d < decisionNodes.size(); d++) {
            for (int parentConfig = 0; parentConfig < nParentConfigs[d]; parentConfig++) {
                values[v] = (int) (Math.random() * nStates[d]);
                maximumValues[v] = nStates[d];
                v++;
            }
        }

    }

    /*"********************
     * Constructor helper *
     **********************/

    private List<List<Node>> orderNodesBySlice(ProbNet probNet) {
        orderedNodesBySlice = new ArrayList<>();

        // Get a blueprint of the nodes of each slice for a correct ordering (higher slices doesn't get ordered
        // so well. This only works for first-order temporal nets.
        ArrayList<Node> sliceNodes = new ArrayList<>();
        for (Node node : ProbNetOperations.sortTopologically(probNet)) {
            if (node.getVariable().getTimeSlice() == 0) {
                sliceNodes.add(node);
            }
        }
        orderedNodesBySlice.add(sliceNodes);

        try {
            for (int slice = 1; slice <= horizon; slice++) {
                sliceNodes = new ArrayList<>();
                for (Node reference : orderedNodesBySlice.get(0)) {
                    // Use of the blueprint here
                    String name = reference.getName().replaceFirst(" \\[\\d+\\]",
                            " [" + Integer.toString(slice) + "]");
                    sliceNodes.add(probNet.getNode(name));
                }
                orderedNodesBySlice.add(sliceNodes);
            }
        } catch (NodeNotFoundException e) {
            logger.error("This should never happen." +
                    " If it occurs is because slice naming (i.e. nodename[i]) has changed its format", e);
        }
        return orderedNodesBySlice;
    }

    /*"*****************
     * Strategy output *
     *******************/

    public List<Potential> getPotentialForm() {
        List<Potential> strategy = new ArrayList<>();

        for (int d = 0; d < decisionNodes.size(); d++) {

            int nCells = nParentConfigs[d] * nStates[d];
            double[] tablePotentialValues = new double[nCells];
            for (int parentConfig = 0; parentConfig < nParentConfigs[d]; parentConfig++) {
                tablePotentialValues[(nStates[d] * parentConfig) + /* Which column */
                        + (values[d* nParentConfigs[d] + parentConfig]) /* Which row */] = 1;
            }

            // Create a potential that says: "I took those random options"
            List<Variable> oldVariables = new ArrayList<>();
            oldVariables.add(decisionNodes.get(d).getVariable());
            for (Node parent : decisionNodes.get(d).getParents()) {
                oldVariables.add(parent.getVariable());
            }

            Potential decisionPotential = new TablePotential(oldVariables, PotentialRole.POLICY, tablePotentialValues);
            strategy.add(decisionPotential);
        }

        return strategy;
    }




    public int[] getCompressedForm() {
        return values;
    }


    /*"********************
     * Brute force method *
     **********************/

    // Create a strategy with the first option (index 0) for every decision
    public void createBaseStrategy() {
        Arrays.fill(this.values, 0);
    }

    /**
     * Converts this strategy in the next. Used to run through every strategy possible. When trying to go beyond the
     * last one (maximum option index for every decision) it will throw IndexOutOfBoundsException.
     *
     * @throws IndexOutOfBoundsException if this is the last strategy (coming from all-zeroes). Use it to stop loops
     */
    public void next() throws IndexOutOfBoundsException {
        tick(0);
    }


    private void tick(int decision) throws IndexOutOfBoundsException {

            values[decision]++;
        // Test if option is out of bounds
        if (values[decision] == maximumValues[decision]) {
            values[decision] = 0;
            tick(decision + 1);
        }

    }

    public double evaluate() {

        TablePotential result = null;

        for (int slice = horizon - 1; slice >= 0; slice--) {

            List<Variable> variablesToRemove = new ArrayList<>(); // Variables of the current slice
            List<TablePotential> slicePotentials = new ArrayList<>();
            try {
                for (Node sliceNode : orderedNodesBySlice.get(slice)) {

                    // Add its potential
                    if (sliceNode.getNodeType() == NodeType.CHANCE) {
                        variablesToRemove.add(sliceNode.getVariable());
                        slicePotentials.add(sliceNode.getPotentials().get(0).getCPT());
                    } else if (sliceNode.getNodeType() == NodeType.DECISION) {
                        // The decision potential comes from the strategy
                        variablesToRemove.add(this.getPotentialForm().get(slice).getCPT().getVariable(0));
                        slicePotentials.add(this.getPotentialForm().get(slice).getCPT());
                    } else {
                        // Correct the utility with the previous slice potential if any
                        TablePotential slicePotential;
                        if (slice == horizon - 1) { // Last slice hasn't correction
                            slicePotential = sliceNode.getPotentials().get(0).getCPT();
                        } else {
                            slicePotential = DiscretePotentialOperations.sum(sliceNode.getPotentials().get(0).getCPT(),
                                    result);
                        }
                        slicePotentials.add(slicePotential);

                    }
                }

            } catch (NonProjectablePotentialException | WrongCriterionException e) {
                logger.error("The potential can't be converted to table", e);
            }

            // Fill variablesToKeep for marginalization
            List<Variable> variablesToKeep = AuxiliaryOperations.getUnionVariables(slicePotentials);
            for (Variable variable : AuxiliaryOperations.getUnionVariables(slicePotentials)) {
                if (variablesToRemove.contains(variable)) {
                    variablesToKeep.remove(variable);
                }
            }

            // Multiply the potentials and marginalize the variables of this slice
            result = DiscretePotentialOperations.multiplyAndMarginalize(slicePotentials, variablesToKeep,
                    variablesToRemove);
            result.setPotentialRole(PotentialRole.JOINT_PROBABILITY);

        }
        return result.getValues()[0];

    }

    /*"*************
     * Random walk *
     ***************/

    public void createRandomStrategy() {
        int v = 0;
        for (int d = 0; d < decisionNodes.size(); d++) {
            for (int parentConfig = 0; parentConfig < nParentConfigs[d]; parentConfig++) {
                values[v] = (int) (Math.random() * nStates[d]);
                v++;
            }
        }
    }



}
