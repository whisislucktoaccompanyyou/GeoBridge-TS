"""Occasional loss-gradient measurements on the shared denoiser output layer."""
import torch


def loss_gradient_diagnostics(generator, terms):
    if generator.backend == 'legacy':
        layer = generator.denoise_fn.final_conv
        scope = 'denoise_fn.final_conv'
    else:
        layer = generator.net.net[-1]
        scope = 'net.output'
    parameters = tuple(layer.parameters())
    gradients, norms = {}, {}
    for name, loss in terms.items():
        values = torch.autograd.grad(loss, parameters, retain_graph=True, allow_unused=True)
        vector = torch.cat([torch.zeros_like(parameter).flatten() if value is None else value.detach().float().flatten()
                            for parameter, value in zip(parameters, values)])
        gradients[name] = vector
        norms[name] = float(vector.norm())
    cosines = {}
    names = list(gradients)
    for i, name in enumerate(names):
        for other in names[i+1:]:
            denominator = norms[name]*norms[other]
            cosines[name+'/'+other] = (float(torch.dot(gradients[name], gradients[other]))/denominator
                                      if denominator > 0 else None)
    return dict(parameter_scope=scope, weighted_gradient_norms=norms, cosine_similarities=cosines)
