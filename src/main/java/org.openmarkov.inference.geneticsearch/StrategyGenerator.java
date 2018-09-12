package org.openmarkov.inference.geneticsearch;

import org.apache.logging.log4j.LogManager;
import org.apache.logging.log4j.Logger;
import org.openmarkov.core.model.network.*;
import org.openmarkov.core.model.network.potential.DeltaPotential;
import org.openmarkov.core.model.network.potential.Potential;
import org.openmarkov.core.model.network.potential.PotentialRole;

import java.util.ArrayList;
import java.util.List;

public class StrategyGenerator {

    private List<Node> decisionNodes;
    protected Logger logger; // The log

    public StrategyGenerator(ProbNet probNet) {

        // Initialize logger associated to class
        this.logger = LogManager.getLogger(StrategyGenerator.class.getName());

        // Get the decision nodes of the net
        for (Node node : probNet.getNodes()) {
            if (node.getNodeType() == NodeType.DECISION) {
                decisionNodes.add(node);
            }
        }
    }

    /**
     * This function creates a random strategy for the probnet
     * @return a list of policy TablePotentials for each decision node
     */
    public List<Potential> getRandomStrategy() {
        // Generate a random strategy
        List<Potential> decisionPotentials = new ArrayList<>();

        logger.info("Number of decision nodes: " + decisionPotentials.size());
        for (Node decisionNode : decisionNodes) {

            // Generate a random decision
            int statesOfNode = decisionNode.getVariable().getNumStates();
            int randomDecision = (int) (Math.random() * statesOfNode);
            State randomState = decisionNode.getVariable().getStates()[randomDecision];


            // Create a potential that says: "I took that random decision"
            List<Variable> oldVariables = new ArrayList<>();
            oldVariables.add(decisionNode.getVariable());
            for (Node parent : decisionNode.getParents()) {
                oldVariables.add(parent.getVariable());
            }

            Potential decisionPotential = new DeltaPotential(oldVariables, PotentialRole.POLICY, randomState);
            decisionPotentials.add(decisionPotential);
            logger.info(decisionPotential.toString());
        }
        return decisionPotentials;
    }
}
