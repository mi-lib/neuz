/* neuZ - Neural Network Library
 * (C)Copyright, Zhidao, since 2020, all rights are reserved.
 */
/*! \file neuz_errmsg.h
 * \brief error and warning messages.
 * \author Zhidao
 */

#ifndef __NEUZ_ERRMSG_H__
#define __NEUZ_ERRMSG_H__

/* NOTE: never include this header file in user programs. */

/* error messages */

#define NZ_ERR_UNKNOWN_FUNC        "unknown output function: %s"
#define NZ_ERR_UNKNOWN_DYN         "unknown dynamics: %s"
#define NZ_ERR_UNKNOWN_LOSS        "unknown loss function: %s"
#define NZ_ERR_UNKNOWN_COMBINE     "unknown combination: %s"
#define NZ_ERR_UNKNOWN_NERVE       "unknown type of nerves: %s"
#define NZ_ERR_UNKNOWN_OPT         "unknown optimizer: %s"
#define NZ_ERR_UNKNOWN_SCHED       "unknown learning-rate schedule: %s"
#define NZ_ERR_DUP_NAME            "duplicate name: %s"
#define NZ_ERR_RESERVED_NAME       "reserved name or character: %s"
#define NZ_ERR_NO_NAME             "a ganglion needs a name"
#define NZ_ERR_GANGLION_NOT_FOUND  "ganglion not found: %s"
#define NZ_ERR_SYNAPSE_NOT_FOUND   "synapse not found: %s"
#define NZ_ERR_NERVE_NOT_FOUND     "nerve not found: %s"
#define NZ_ERR_NEURON_NOT_FOUND    "neuron %d not found in %s"
#define NZ_ERR_INVALID_SIZE        "invalid size %d"
#define NZ_ERR_INVALID_DELAY       "invalid delay %d"
#define NZ_ERR_INVALID_DT          "invalid time step %g"
#define NZ_ERR_SHAPE_MISMATCH      "shape mismatch between %s and %s"
#define NZ_ERR_SYNAPSE_SHAPE       "synapse %s has an inconsistent shape"
#define NZ_ERR_ALGEBRAIC_LOOP      "algebraic loop through %s (every loop needs a delay)"
#define NZ_ERR_NERVE_TO_SOURCE     "a nerve cannot enter an input or a constant ganglion %s"
#define NZ_ERR_NERVE_FROM_BIAS     "a nerve from the constant ganglion cannot be added to %s; set a bias instead"
#define NZ_ERR_LOCKED              "capacity is locked; %s is not allowed"
#define NZ_ERR_CAPACITY            "capacity of %s is not enough"
#define NZ_ERR_RLS_CONDITION       "RLS cannot be attached to %s: %s"
#define NZ_ERR_LOSS_SOURCE         "a loss cannot be attached to an input or a constant ganglion %s"
#define NZ_ERR_SYNAPSE_IN_USE      "synapse %s is still referred by a nerve"
#define NZ_ERR_GANGLION_IN_USE     "ganglion %s is still connected by a nerve"
#define NZ_ERR_ZTK_KEY             "invalid value of key %s in %s"
#define NZ_ERR_ZTK_OVERRIDE        "inconsistent override of %s"
#define NZ_ERR_ZBD_FORMAT          "invalid neuZ binary file: %s"
#define NZ_ERR_ZBD_VERSION         "unsupported version %d of neuZ binary file"
#define NZ_ERR_ZBD_RECORD          "record not found in neuZ binary file: %s"
#define NZ_ERR_CONV_SHAPE          "shape of %s does not match the convolution of %s"
#define NZ_ERR_CONV_SPATIAL        "convolution needs spatial axes: %s"
#define NZ_ERR_CONV_KERNEL         "kernel of size %d is larger than the padded axis %d of %s"
#define NZ_ERR_TOO_MANY_STATES     "dynamics %s has too many internal states"
#define NZ_ERR_INVALID_DROPOUT     "invalid rate of dropout %g"
#define NZ_ERR_UNKNOWN_DROPOUT_UNIT "unknown unit of dropout: %s"
#define NZ_ERR_ARMIJO_ONLINE       "the optimizer armijo is only for batch learning; use nzNetTrainOnce()"
#define NZ_ERR_DIVIDE_DISABLED     "a disabled neuron %d of %s cannot be divided"
#define NZ_ERR_DIVIDE_GANGLION     "neurons of %s cannot be divided, since it is an input ganglion or has a loss"
#define NZ_ERR_DIVIDE_TIED         "synapse %s ties the incoming and outgoing weights of neurons to be divided"
#define NZ_ERR_FUNCGRAD_SOURCE     "derivatives of the output function cannot be accumulated in an input or a constant ganglion %s"
#define NZ_ERR_FUNCGRAD_FUNC       "output function %s of %s is not elementwise"
#define NZ_ERR_FUNCGRAD_NONE       "no derivative of the output function has been accumulated in %s"
#define NZ_ERR_NO_MOTHER           "no neuron of %s can be divided"
#define NZ_ERR_DROPOUT_SOURCE      "dropout cannot be applied to an input or a constant ganglion %s"
#define NZ_ERR_COPY_SHAPE          "shape of synapse of nerve %s<-%s differs from that of the corresponding synapse"
#define NZ_ERR_COPY_AMBIGUOUS      "synapse of nerve %s<-%s corresponds to more than one synapse"
#define NZ_ERR_COMBINE_SOURCE      "a combination cannot be set to an input or a constant ganglion %s"
#define NZ_ERR_PICK_GANGLION       "%s is not a ganglion of the network to be picked"
#define NZ_ERR_PICK_BIAS           "the constant ganglion %s cannot be an end of a picked network"
#define NZ_ERR_PICK_NO_OUTPUT      "no output ganglion is given to pick a network"
#define NZ_ERR_BIAS_SPATIAL        "ganglion %s without spatial axes cannot have a spatial bias"
#define NZ_ERR_BIAS_SHARED         "the bias of ganglion %s is shared, and cannot be converted"
#define NZ_ERR_MOD_SHAPE           "inconsistent shapes of ganglia %s, %s and the modulator %s of a modulated nerve"
#define NZ_ERR_MOD_RESTRUCT        "neurons of ganglion %s connected by a modulated nerve cannot be inserted or deleted"
#define NZ_ERR_MOD_IO              "a modulated nerve %s<-%s cannot be written yet"

/* warning messages */

#define NZ_WARN_GRADCHECK_KINK     "a kink is found at an element of %s; excluded from the gradient check"

#endif /* __NEUZ_ERRMSG_H__ */
