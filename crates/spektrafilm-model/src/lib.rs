/// Implement `Display` for enums that serde writes as a name: it writes the name that
/// the parameter files use.
#[macro_export]
#[doc(hidden)]
macro_rules! display_serde_name {
    ($($name:ty),+ $(,)?) => {$(
        impl std::fmt::Display for $name {
            fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                serde::Serialize::serialize(self, formatter)
            }
        }
    )+};
}

pub mod couplers;
pub mod density_curves;
pub mod diffusion;
pub mod glare;
pub mod grain;
