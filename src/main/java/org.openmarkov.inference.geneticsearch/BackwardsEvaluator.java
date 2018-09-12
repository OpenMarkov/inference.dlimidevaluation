package org.openmarkov.inference.geneticsearch;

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
import java.util.List;

public class BackwardsEvaluator {

    private List<Potential> strategy;
    ProbNet probNet;
    private int horizon;
    private Logger logger;

    public BackwardsEvaluator(List<Potential> strategy, ProbNet probNet, int horizon) {
        this.strategy = strategy;
        this.probNet = probNet;
        this.horizon = horizon;
        this.logger = LogManager.getLogger(BackwardsEvaluator.class.getName());
    }

    public double evaluate() {

        // Get a blueprint of the nodes of each slice for a correct ordering (higher slices doesn't get ordered
        // so well. This only works for first-order temporal nets.
        List<Node> sliceNodeOrder = new ArrayList<>();
        for (Node node : ProbNetOperations.sortTopologically(probNet)) {
            if (node.getVariable().getTimeSlice() == 0) {
                sliceNodeOrder.add(node);
            }
        }


        // Dummy potential
        TablePotential result = new TablePotential(new ArrayList<Variable>(), PotentialRole.JOINT_PROBABILITY);

        for (int slice = horizon - 1; slice >= 0; slice--) {

            // Loop variables
            String name;
            Node sliceNode;
            List<Variable> variablesToRemove = new ArrayList<>();
            List<TablePotential> slicePotentials = new ArrayList<>();

            try {
                for (Node reference : sliceNodeOrder) {
                    // Use of the blueprint here
                    name = reference.getName().replaceFirst(" \\[\\d+\\]",
                            " [" + Integer.toString(slice) + "]");
                    sliceNode = probNet.getNode(name);

                    // Add the potential
                    if (sliceNode.getNodeType() == NodeType.CHANCE) {
                        variablesToRemove.add(sliceNode.getVariable());
                        slicePotentials.add(sliceNode.getPotentials().get(0).getCPT());
                    } else if (sliceNode.getNodeType() == NodeType.DECISION) {
                        // The decision potential comes from the random strategy generated
                        variablesToRemove.add(strategy.get(slice).getCPT().getVariable(0));
                        slicePotentials.add(strategy.get(slice).getCPT());
                    } else {
                        // Correct the utility with the previous slice potential if any
                        TablePotential slicePotential;
                        if (slice == horizon - 1) {
                            slicePotential = sliceNode.getPotentials().get(0).getCPT();
                        } else {
                            slicePotential = DiscretePotentialOperations.sum(sliceNode.getPotentials().get(0).getCPT(),
                                    result);
                        }
                        slicePotentials.add(slicePotential);

                    }
                }

            } catch (NodeNotFoundException e) {
                logger.error("This should never happen. Name should be correct.");
                logger.trace(e.getStackTrace());
            } catch (NonProjectablePotentialException | WrongCriterionException e) {
                logger.error("The potential can't be converted to table");
                logger.trace(e.getStackTrace());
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
}
