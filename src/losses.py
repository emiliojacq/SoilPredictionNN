def masked_mse(pred, y, mask):
    # squared error, counting only the entries where the true value exists
    se = (pred - y) ** 2 * mask
    per_target = se.sum(0) / mask.sum(0).clamp(min=1)   # average per target over known values
    return per_target.mean()                            # then average over targets